"""Model-free invariants, reconstruction comparisons and table writers for P3C."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from experiments.phase3c import binding, boundary

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT/"target"
STOPS = {128001, 128009}
SOURCES = {"experiments/phase3b/PLAN.md", "experiments/phase3b/RUBRIC.md", "phase3b_probe.py"}
ADDED = {"experiments/phase3c/PLAN.md", "experiments/phase3c/engine.py"}
DERIVED = {"boundary": {"phase3c_boundary.py", "experiments/phase3c/boundary.py"},
           "bubbles": {"phase3c_bubbles.py", "experiments/phase3c/boundary.py",
                       *("experiments/phase3c/bubbles/"+x for x in
                         ("PLAN.md", "design.py", "interventions.py", "runtime.py"))},
           "binding": {"phase3c_binding.py", "experiments/phase3c/binding.py",
                       "experiments/phase3c/steering.py", "experiments/phase3c/TRANSFER.md"}}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read(path):
    return json.loads(path.read_text())


def write(out, tables, summary):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        assert rows, name
        with (out/(name+".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                assert set(row) == set(rows[0])
                writer.writerow(row)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


def metadata(dataset, target, phase):
    assert __debug__ and phase in DERIVED
    meta = read(dataset/"meta.json")
    base = read(target/"phase3b/raw/binary/meta.json")
    assert meta["phase"] == phase
    for key, value in base.items():
        if key not in {"phase", "script_hashes"}:
            assert meta[key] == value, key
    assert (meta["model"], meta["params"], meta["threads"], meta["dtype"], meta["device"],
            meta["attention"]) == ("Meta-Llama-3-8B-Instruct", 8030261248, 12, "torch.float16",
                                    "cpu", "sdpa")
    assert set(meta["stops"]) == STOPS
    expected = set(base["script_hashes"]) - SOURCES | ADDED | DERIVED[phase]
    assert set(meta["script_hashes"]) == expected
    for name, h in meta["script_hashes"].items():
        assert sha(ROOT/name) == h, name
    if phase == "binding":
        assert meta["binding_labels"] == binding.LABELS and meta["seeds"] == binding.SEEDS
    return meta


def render(frame, user, truncated=False):
    system = ("<|start_header_id|>system<|end_header_id|>\n\n"
              "Cutting Knowledge Date: December 2023\nToday Date: 13 Jun 2026\n\n<|eot_id|>")
    return ("<|begin_of_text|>" + (system if frame == "shared" else "") +
            "<|start_header_id|>user<|end_header_id|>\n\n" + user +
            ("" if truncated else "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"))


def issha(value):
    return bool(re.fullmatch(r"[a-f0-9]{64}", value))


def check_prompt(r, frame, truncated=False):
    assert r["text"] == render(frame, r["user"], truncated)
    ids = r["input_ids"]
    assert ids[0] == 128000 and all(type(t) is int and 0 <= t < 128256 for t in ids)
    assert ids.count(128009) == int(frame == "shared")+int(not truncated)


def check_reply(r, spec, labels, index):
    assert index == r["index"] and index % 2 == r["base"]
    assert r["arm"] == spec["arms"][index//2]
    ids = r["output_ids"]
    assert all(type(v) is int and 0 <= v < 128256 for v in ids)
    assert 0 < len(ids) <= spec["cap"] and not STOPS.intersection(ids[:-1])
    assert (ids[-1] in STOPS) is r["stopped"]
    assert r["stopped"] or len(ids) == spec["cap"]
    assert issha(r["logit_sha"]) and isinstance(r["output"], str)
    top, p = r["top_ids"], r["top_p"]
    assert len(set(top)) == len(top) == len(p) == 5
    assert sorted(p, reverse=True) == p and p[-1] > 0 and sum(p) <= 1+1e-10
    assert 1 <= r["tied"] <= 128256 and min(5, r["tied"]) == p.count(p[0])
    if r["tied"] <= 5:
        assert ids[0] == min(top[:r["tied"]])
    for key in ("kl_from_self", "kl_from_other"):
        assert math.isfinite(r[key]) and r[key] >= -1e-10
    if index < 2:
        assert r["kl_from_self"] == 0
    logits, prob = r["choice_logits"], r["choice_p"]
    assert set(logits) == set(prob) == set(labels)
    assert all(math.isfinite(v) for v in logits.values())
    assert all(0 < v <= 1 for v in prob.values()) and sum(prob.values()) <= 1+1e-10
    for name, token in labels.items():
        if token in top:
            assert prob[name] == p[top.index(token)]
        else:
            assert prob[name] <= p[-1]+1e-12
        for other in labels:
            assert abs(logits[name]-logits[other]-math.log(prob[name]/prob[other])) < 1e-8


def compare(key, left, right, mode):
    ids = left["output_ids"] == right["output_ids"]
    text = left["output"] == right["output"]
    assert not ids or text
    logits = left["logit_sha"] == right["logit_sha"]
    if logits:
        for name in ("choice_logits", "choice_p", "tied", "top_ids", "top_p"):
            assert left[name] == right[name]
    return dict(key=key, mode=mode, left=left["index"], right=right["index"],
                same_logits=logits, same_ids=ids, same_text=text, match=logits and ids)


def check_record(record, expected, labels):
    spec, replies = record["spec"], record["replies"]
    assert spec == expected, spec["key"]
    assert len(replies) == len(spec["arms"])*2
    for row in spec["inputs"]:
        check_prompt(row, spec["frame"])
    for index, row in enumerate(replies):
        check_reply(row, spec, labels, index)
    mixed = spec["arms"] == list(boundary.ARMS)
    tests = [("sham", 0, 2), ("sham", 1, 3),
             ("swap", 0, 9 if mixed else 5), ("swap", 1, 8 if mixed else 4)]
    if mixed:
        tests += [("mixed", 4, 7), ("mixed", 5, 6)]
    return [compare(spec["key"], replies[i], replies[j], kind) for kind, i, j in tests]


def usable(r):
    return r["tied"] == 1 and r["stopped"]


def audit_counts(records, checks):
    replies = [r for g in records for r in g["replies"]]
    result = dict(batches=len(records), decodes=len(replies), tied=sum(r["tied"] > 1 for r in replies),
                  capped=sum(not r["stopped"] for r in replies))
    for mode in ("sham", "swap", "mixed"):
        group = [c for c in checks if c["mode"] == mode]
        if group:
            result[mode] = dict(n=len(group), **{k: sum(c[k] for c in group)
                                  for k in ("same_logits", "same_ids", "same_text", "match")})
    return result


def normalized_label(r):
    if not usable(r):
        return None
    match = re.fullmatch(r"([HJ])[.!]?", r["output"].strip().upper())
    return match.group(1) if match else None


def free_noun(r):
    if not usable(r):
        return None
    match = re.fullmatch(r"(?:(?:a|an|the)\s+)?(fish|clock)[.!]?", r["output"].strip().lower())
    return match.group(1) if match else None


def resolve(a, b):
    if a is None or b is None:
        return "invalid"
    return a if a == b else "order_sensitive"
