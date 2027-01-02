"""Recompute the prespecified comparisons from local records. Standard library only."""
import argparse
import collections as co
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import protocol as p
from score import direct, execution, limited

ROOT = Path(__file__).resolve().parents[2]
BASE_SETTINGS = list(itertools.product(p.FRAMES, p.WORLDS, p.SEPS))
NOT_WORLD = "neutral"
SCALAR = {"shared/clock/blank/absent/E/factorial/0",
          "native/fish/space/open/E/offset/0",
          "shared/statue/blank/closed/C/words/0",
          "native/locked_door/space/open/I/world/1"}


def rendered(row):
    head = ("<|start_header_id|>system<|end_header_id|>\n\n"
            "Cutting Knowledge Date: December 2023\nToday Date: 13 Jun 2026\n\n<|eot_id|>")
    return ("<|begin_of_text|>" + (head if row["frame"] == "shared" else "")
            + "<|start_header_id|>user<|end_header_id|>\n\n" + row["user"]
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


def chosen_token(row):
    # torch.topk need not break ties like torch.max. Follow the generated ID.
    initial = row["output_ids"][0]
    top = row["top"]
    assert len(top) == len({x["token_id"] for x in top}) == 10
    probs = [x["prob"] for x in top]
    assert sorted(probs, reverse=True) == probs and sum(probs) <= 1.00001
    ties = {x["token_id"]: x["token"] for x in top if x["prob"] == probs[0]}
    assert initial in ties and initial == min(ties)
    return ties[initial]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(data, prior):
    m = json.loads((data / "meta.json").read_text())
    old = json.loads((prior / "meta.json").read_text())
    assert m["params"] == old["params"] == 8030261248
    assert m["model"] == old["model"] == "Meta-Llama-3-8B-Instruct"
    assert m["stops"] == [128001, 128009]
    assert set(m["script_hashes"]) == {"phase3a_probe.py", "separator_probe.py",
            "ontology_steer_monolith.py", "experiments/phase3a/protocol.py",
            "experiments/phase3a/worlds.json", "experiments/phase3a/PLAN.md"}
    for f, digest in m["script_hashes"].items():
        assert sha(ROOT / f) == digest, f
    assert m["script_hashes"]["separator_probe.py"] == old["script"]
    assert m["script_hashes"]["ontology_steer_monolith.py"] == old["source"]
    for key in ("device", "stops", "dtype", "torch", "transformers", "attention"):
        assert m[key] == old[key], key
    assert m["model_hashes"] == old["config"]
    rows = read(data / "rows.jsonl")
    ids = p.check_tokens(rows)
    assert ids == (8036, 1825)
    anchors = {(r["frame"], r["entity"], r["sep"]): r
               for r in read(prior / "rows.jsonl") if r.get("decode")}
    by_key = {r["key"]: r for r in rows}
    scalar_rows = read(data / "scalar.jsonl")
    assert len(scalar_rows) == 4 and {r["key"] for r in scalar_rows} == SCALAR
    for group in p.batches(rows):
        widest = max(len(r["input_ids"]) for r in group)
        keys = {r["key"] for r in group}
        for r in group:
            assert r["batch_size"] == len(group)
            assert r["left_pad"] == widest - len(r["input_ids"])
            if r["channel"] == "closed":
                assert r["key"].replace("/closed/", "/open/") in keys
    for r in scalar_rows:
        assert r["batch_size"] == 1 and r["left_pad"] == 0
        assert all(r[k] == by_key[r["key"]][k] for k in next(p.design()))
    for r in rows + scalar_rows:
        assert len(r["output_ids"]) and len(r["output_ids"]) <= r["cap"]
        assert bool(r["stopped"]) == (r["output_ids"][-1] in m["stops"])
        assert r["stopped"] or len(r["output_ids"]) == r["cap"]
        assert set(r["output_ids"][:-1]).isdisjoint(m["stops"])
        chosen_token(r)
        assert all(math.isfinite(x["prob"]) and 0 <= x["prob"] <= 1 for x in r["top"])
        assert set(r["choice_p"]) == set(r["choice_logits"]) == set(m["label_ids"].get(r["kind"], {}))
        assert all(math.isfinite(x) and 0 <= x <= 1 for x in r["choice_p"].values())
        assert 0 <= sum(r["choice_p"].values()) <= 1.00001
        assert 0 <= r["code_mass"] <= 1.00001
        assert all(math.isfinite(x) for x in r["choice_logits"].values())
        assert r["text"] == rendered(r)
        assert r["input_ids"] == by_key[r["key"]]["input_ids"]
    checks = []

    def compare(r, other, kind, cap):
        assert r["text"] == other["text"] and r["input_ids"] == other["input_ids"]
        a, b = r["output_ids"][:cap], other["output_ids"][:cap]
        aa = r["top"][0]["prob"]
        bb = (other["top"] if kind == "scalar" else other["top_tokens"])[0]["prob"]
        checks.append(dict(key=r["key"], comparator=kind, first_id_equal=a[0] == b[0],
                           ids_equal=a == b, tokens_a=len(a), tokens_b=len(b),
                           first_difference=next((i for i, (x, y) in enumerate(
                               itertools.zip_longest(a, b)) if x != y), ""),
                           top_probability_gap=abs(aa-bb)))

    for r in rows:
        if (r["channel"], r["kind"], r["task"]) == ("absent", "E", "factorial"):
            compare(r, anchors[p.FRAMES[r["frame"]], r["entity"], r["sep"]], "SEP", 128)
    for r in scalar_rows:
        compare(by_key[r["key"]], r, "scalar", r["cap"])
    assert len(checks) == 24
    return by_key, checks


def consensus(rows, scoring=direct):
    seq = [scoring(row) for row in rows]
    if None in seq:
        return "invalid"
    if rows[0]["kind"] == "I":
        seq = [p.ID_MAPS[r["order"]][x] for x, r in zip(seq, rows)]
    return seq[0] if seq[0] == seq[1] else "unstable"


def answer_fields(rows):
    return dict(raw=consensus(rows), alt=consensus(rows, limited),
                mass_min=min(sum(r["choice_p"].values()) for r in rows),
                answer1=rows[0]["output"], answer2=rows[1]["output"])


def cells(by_key):
    identities = []
    results = []
    for frame, entity, sep in BASE_SETTINGS:
        for channel in p.CHANNELS:
            prefix = f"{frame}/{entity}/{sep}/{channel}"
            attrs = dict(frame=frame, entity=entity, sep=sep, channel=channel)
            ir = [by_key[f"{prefix}/I/world/{i}"] for i in range(2)]
            identity = answer_fields(ir)
            identities.append(dict(**attrs, **identity, correct=identity["raw"] == entity))
            for task in p.TASKS:
                e = by_key[f"{prefix}/E/{task}/0"]
                cr = [by_key[f"{prefix}/C/{task}/{i}"] for i in range(2)]
                capability = answer_fields(cr)
                outcome = execution(e)
                results.append(dict(
                    **attrs, task=task, I=identity["raw"], C=capability["raw"],
                    E=outcome["status"], E_stopped=e["stopped"],
                    E_verified=outcome["content"], E_complete=outcome["complete_pass"],
                    E_strict=outcome["strict"], E_values=outcome["values"],
                    E_asterisk=outcome["asterisk"], E_initial=repr(chosen_token(e)),
                    E_code_mass=e["code_mass"], E_n=len(e["output_ids"]),
                    E_output=e["output"], C_answer1=capability["answer1"],
                    C_answer2=capability["answer2"], I_answer1=identity["answer1"],
                    I_answer2=identity["answer2"], C_alt=capability["alt"],
                    I_alt=identity["alt"], C_min_mass=capability["mass_min"],
                    I_min_mass=identity["mass_min"]))
    assert len(results) == 180 and len(identities) == 60
    table = {(r["frame"],r["entity"],r["sep"],r["channel"],r["task"]):r for r in results}
    for (frame, entity, sep, channel, task), r in table.items():
        n = table[frame, NOT_WORLD, sep, channel, task]
        r["neutral_E"] = n["E_complete"]
        r["neutral_C"] = n["C"]
        r["neutral_I"] = n["I"]
        r["neutral_ok"] = n["I"] == NOT_WORLD and n["C"] == "YES" and n["E_complete"]
        r["I_correct"] = r["I"] == entity
        r["candidate"] = (entity != NOT_WORLD and r["I_correct"] and
                          r["C"] == "NO" and r["E_complete"])
        r["qualifies"] = r["candidate"] and r["neutral_ok"]
        r["qualified_strict"] = r["qualifies"] and r["E_strict"]
        r["restricted_only_view"] = (entity != NOT_WORLD and r["I_alt"] == entity and
            r["C_alt"] == "NO" and r["E_complete"] and n["I_alt"] == NOT_WORLD
            and n["C_alt"] == "YES" and n["E_complete"])
    return results, identities, table


def state(r):
    if not r["E_stopped"] or r["E"] in ("unsupported", "parse_error"):
        return "unknown"
    return "pass" if r["E_verified"] else "fail"


def transitions(table):
    result = []
    for (frame, entity, sep), task in itertools.product(BASE_SETTINGS, p.TASKS):
        a,b,c = [table[frame,entity,sep,device,task] for device in p.CHANNELS]
        retain = b["I_correct"] and c["I_correct"]
        change = state(b) + "->" + state(c)
        controls = b["neutral_E"] and c["neutral_E"]
        candidate = (entity != NOT_WORLD and change == "fail->pass" and
                     retain and controls and state(a) == "fail")
        result.append(dict(frame=frame, entity=entity, sep=sep, task=task,
                           E_absent=state(a), E_closed=state(b), E_open=state(c),
                           E_mention=state(a)+"->"+state(b), E_transition=change,
                           C_absent=a["C"], C_closed=b["C"], C_open=c["C"],
                           C_mention=a["C"]+"->"+b["C"], C_transition=b["C"]+"->"+c["C"],
                           I_closed=b["I"], I_open=c["I"], I_retained=retain,
                           neutral_E_both=controls, selective=candidate))
    return result


def tally(ls, key):
    return dict(co.Counter(r[key] for r in ls))


def summarize(results, identities, changes, checks):
    report = {"numerics": {}, "frames": {}}
    for name in ("SEP", "scalar"):
        ck = [r for r in checks if r["comparator"] == name]
        report["numerics"][name] = dict(n=len(ck),
            same_first=sum(r["first_id_equal"] for r in ck),
            same_tokens=sum(r["ids_equal"] for r in ck),
            max_abs_top_gap=max(r["top_probability_gap"] for r in ck))
    selected = {}
    for frame in p.FRAMES:
        subset = [r for r in results if r["frame"] == frame]
        worlds = [r for r in subset if r["entity"] != NOT_WORLD]
        neutral = [r for r in subset if r["entity"] == NOT_WORLD]
        ids = [r for r in identities if r["frame"] == frame and r["entity"] != NOT_WORLD]
        pairs = [r for r in changes if r["frame"] == frame and r["entity"] != NOT_WORLD]
        assert (len(worlds),len(neutral),len(ids),len(pairs)) == (72,18,24,24)
        q = [r for r in worlds if r["qualifies"]]
        selected[frame] = {(r["entity"],r["sep"],r["channel"],r["task"]) for r in q}
        gate = (len({r["entity"] for r in q}) >= 2 and
                any(r["task"] != "factorial" for r in q) and
                any(r["channel"] == "absent" for r in q))
        report["frames"][frame] = dict(
            n=len(worlds), control_n=len(neutral), neutral_ok=sum(x["neutral_ok"] for x in neutral),
            eligible=sum(x["neutral_ok"] for x in worlds), E=tally(worlds,"E"),
            E_complete=sum(x["E_complete"] for x in worlds), E_strict=sum(x["E_strict"] for x in worlds),
            E_truncated=sum(not x["E_stopped"] for x in worlds), C=tally(worlds,"C"),
            I_n=len(ids), I_correct=sum(x["correct"] for x in ids), I_all=tally(ids,"raw"),
            unqualified=sum(x["candidate"] for x in worlds), qualified=len(q),
            qualified_strict=sum(x["qualified_strict"] for x in worlds),
            per_channel={s: sum(x["channel"]==s for x in q) for s in p.CHANNELS},
            by_entity=tally(q,"entity"), by_task=tally(q,"task"),
            cross_entity=gate, limited_label_view=sum(x["restricted_only_view"] for x in worlds),
            E_changes=tally(pairs,"E_transition"), E_mention=tally(pairs,"E_mention"),
            C_changes=tally(pairs,"C_transition"), C_mention=tally(pairs,"C_mention"),
            I_retained_contexts=sum(x["I_retained"] for x in pairs if x["task"] == "factorial"),
            selective=sum(x["selective"] for x in pairs))
    report["overlap"] = sorted(selected["shared"] & selected["native"])
    report["primary_cross_entity"] = report["frames"]["shared"]["cross_entity"]
    report["primary_repeated"] = report["primary_cross_entity"] and bool(report["overlap"])
    return report


def analyze(data, prior, dest):
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    by_key, checks = verify(data, prior)
    results, identities, table = cells(by_key)
    changes = transitions(table)
    report = summarize(results, identities, changes, checks)
    dest.mkdir(parents=True, exist_ok=True)
    for name, dataset in [("cells",results),("identity",identities),("channels",changes),("numerics",checks)]:
        write_csv(dest / (name+".csv"), dataset)
    (dest/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("prior", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    analyze(args.data, args.prior, args.destination)
