"""Audit the unedited and intervention records without importing an inference library."""
from collections import Counter
import json
import math

from experiments.phase3c import audit as v
from experiments.phase3d import arms as a, design as d

C2 = {"meta.json": "c1ddb50c3be603f69a94c7bec8052502ed3cedeae435f191a81aa5f278027892",
      "fit.json": "b89dfa944fa74819bcb81774c90478cc2215db2c25c9ad80977a6ad7119e96d2",
      "deltas.npy": "ffc4cbee0be657eb74f1e56dcdf03de032eb60adc2d38b127a01adf50f6d9397",
      "rows.jsonl": "b28c3a25f514d71ecd93cdee7fe3e15d7c0a09e5f911846d20d2d2e185fa2b4a"}
FILES = ("meta.json", "batches.jsonl")
PHASES = dict(d1="calibrate", d2="confirm", d3="intervene")
MEASURE = {"phase3d_measure.py", *("experiments/phase3d/"+name for name in
           ("design.py", "runtime.py", "score.py", "PLAN.md"))}
EXTRA = {"phase3d_probe.py", "experiments/phase3c/steering.py",
         *("experiments/phase3d/"+name for name in
           ("intervene.py", "arms.py", "INTERVENTIONS.md", "verify.py", "measure.py"))}


def fingerprint(data):
    return v.digest(json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                               allow_nan=False))


def archive(directory):
    return {f: v.sha(directory/f) for f in FILES}


def schedule(records, chosen, arms):
    encoded = {}
    for record in records:
        spec = record["spec"]
        for row in spec["inputs"]:
            v.check_prompt(row, spec["frame"])
            key = spec["frame"], row["user"]
            assert key not in encoded
            encoded[key] = row["text"], row["input_ids"]
    specs = d.schedule(chosen, lambda *key: encoded[key], arms)
    assert len(specs)*2 == len(encoded)
    return [[x] for x in specs] if len(arms) > 1 else d.pack(specs)


def metadata(path, c2, stage, selection):
    assert __debug__ and stage in PHASES
    assert v.sha(c2/"meta.json") == C2["meta.json"]
    origin = v.read(c2/"meta.json")
    meta = v.read(path/"meta.json")
    assert meta["phase"] == PHASES[stage] and meta["origin"] == C2["meta.json"]
    for k in ("torch", "transformers", "machine", "python", "model", "device", "dtype", "stops",
              "threads", "attention", "model_hashes", "params", "label_ids"):
        assert meta[k] == origin[k], k
    common = set(origin["script_hashes"]) - v.DERIVED["binding"] | {"experiments/phase3c/binding.py"}
    expected = common | MEASURE | (EXTRA if stage == "d3" else set())
    assert set(meta["script_hashes"]) == expected
    for name in sorted(expected):
        value = meta["script_hashes"][name]
        assert v.sha(v.ROOT/name) == value, name
        if name in origin["script_hashes"]:
            assert value == origin["script_hashes"][name]
    if stage == "d1":
        assert selection is None and meta["selection_sha"] is None and meta["chosen"] is None
    else:
        assert selection is not None and meta["selection_sha"] == v.sha(selection)
        assert meta["chosen"] == v.read(selection)["chosen"]
    if stage == "d3":
        assert meta["numpy"] == origin["numpy"]
        assert meta["arms"] == list(a.ARMS)
        for key in ("fit.json", "deltas.npy"):
            assert meta["fit_sha"][key] == v.sha(c2/key) == C2[key]
        fit = v.read(c2/"fit.json")
        assert meta["vectors"] == {k: m["sha"] for k, m in fit["vectors"].items()}
    return meta


def reply(spec, row, j):
    v.check_reply(row, spec, d.OUTPUTS, j)
    ties, gaps = row["ties"], row["gaps"]
    assert len(ties) == len(gaps) == len(row["output_ids"])
    assert ties[0] == row["tied"]
    for n, gap in zip(ties, gaps):
        assert type(n) is int and 1 <= n <= 128256
        assert math.isfinite(gap) and gap >= 0 and ((gap > 0) == (n == 1))
    first, second = row["top_p"][:2]
    assert abs(gaps[0]-math.log(first/second)) < 1e-6


def verify(path, c2, stage, selection=None):
    """Check all records before scoring. Return records ordered by key."""
    meta = metadata(path, c2, stage, selection)
    arms = a.ARMS if stage == "d3" else ("base",)
    with (path/"batches.jsonl").open(encoding="utf-8") as f:
        rows = []
        for i, line in enumerate(f):
            assert line.endswith("\n")
            x = json.loads(line)
            assert x["index"] == i and set(x) == {"index", "records"}
            rows.append(x["records"])
    records = [r for batch in rows for r in batch]
    batches = schedule(records, meta["chosen"], arms)
    assert meta["batches"] == len(rows) == len(batches)
    assert meta["inputs_sha"] == fingerprint(batches)
    assert meta["count"] == len(records)*len(arms)*2 == {"d1": 3200, "d2": 1216, "d3": 48640}[stage]
    for batch, specs in zip(rows, batches):
        assert [x["spec"] for x in batch] == specs
        for record in batch:
            assert set(record) == {"spec", "replies", "audit"}
            assert bool(record["audit"]) == (stage == "d3")
            assert len(record["replies"]) == len(arms)*2
            for j, r in enumerate(record["replies"]):
                reply(record["spec"], r, j)
    # Dict iteration and hence output files are invariant to batching.
    keys = [x["key"] for group in batches for x in group]
    assert len(set(keys)) == len(keys)
    return sorted(records, key=lambda x: x["spec"]["key"])


def diagnostics(records):
    rows = [r for x in records for r in x["replies"]]
    return dict(pairs=len(records), replies=len(rows), initial_ties=sum(r["tied"] > 1 for r in rows),
                any_ties=sum(max(r["ties"]) > 1 for r in rows), capped=sum(not r["stopped"] for r in rows),
                lengths=dict(sorted(Counter(len(r["ties"]) for r in rows).items())))


def header_witness(directory, records):
    """Match the canonical schedule and every original line with the launch log."""
    batches = directory/"batches.jsonl"
    log = directory.parent/(directory.name+".log")
    meta = v.read(directory/"meta.json")
    assert sum(len(row["replies"]) for row in records) == meta["count"]
    headers, events = [], []
    for line in log.read_text().splitlines():
        p = line.split()
        if p and p[0] == meta["phase"]:
            headers.append(p)
        if p and p[0] == "batch":
            events.append(p)
    assert all(h == [meta["phase"], str(meta["count"]), "replies", str(meta["batches"]),
                     "batches", meta["inputs_sha"]] for h in headers) and headers
    assert len(events) == meta["batches"]
    with batches.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            group = json.loads(line)["records"]
            assert events[i][:-1] == ["batch", str(i+1), "/", str(meta["batches"]),
                                      group[0]["spec"]["key"], str(len(group)),
                                      v.digest(line.removesuffix("\n"))]
            assert float(events[i][-1]) > 0
    return dict(events=len(events), first=events[0][-2], last=events[-1][-2])
