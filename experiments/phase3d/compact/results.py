"""Evaluate the matched-format addendum and the separate short-window experiment."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.phase3c import audit as v
from experiments.phase3d import dissociation as ds, rule, score as s, verify as w
from experiments.phase3d.compact import audit, masks as m


def units(left, right, arms):
    """Use only the specified observed arms. No missing or substituted generated answer."""
    records = left+right
    assert len(records) == len({x["spec"]["key"] for x in records}) == 416
    assert all(m.keep(x["spec"], "d4a") for x in left)
    assert all(m.keep(x["spec"], "d4b") for x in right)
    points = [p for p in s.points(records) if p["arm"] in arms]
    assert len(points) == 832*len(arms)
    assert all(p["method"] == ("partner.word" if p["phrase"] == "labeled" else "partner.free")
               for p in points if p["route"] == "K")
    rows = list(ds.units(s.reduce_probes(points)))
    assert Counter(x["arm"] for x in rows) == {k: 64 for k in arms}
    return rows


def prepared(d2, twin):
    original = units(list(m.original(d2, twin, "d4a").values()),
                     list(m.original(d2, twin, "d4b").values()), ("base",))
    return original


def build(first, rest, original, supplement):
    arms = m.COMMON + m.PREVIOUS if supplement else m.SHORT
    edited = units(first, rest, arms)
    tables = ds.evaluate(edited, original, with_boundaries=supplement)
    return tables, ds.coverage(tables)


def ceilings(tables, bounds):
    by = {(r["arm"], r["layout"]): r for r in bounds}
    comparison = []
    for case in tables["pairs"]:
        arm = case["arm"]
        old = by[arm, case["layout"]]
        hit = case["joint_hit"]
        assert bool(old["measured"]) <= hit <= bool(old["upper"])
        assert case["phrase"] == "labeled" or old["measured"] == hit
        comparison.append(dict(arm=arm, layout=case["layout"], was_measured=old["measured"],
                               was_unknown_possible=old["unknown_possible"], eligible=case["joint_eligible"],
                               observed_hit=hit, previous_upper=old["upper"]))
    return comparison


def analyze(raw, c2, out, complete, logs):
    pick = out/"selection.json"
    d2, d3 = [w.verify(raw/k, c2, k, pick) for k in ("d2", "d3")]
    assert v.read(out/"d2x/summary.json")["archive"] == w.archive(raw/"d2x")
    earlier = v.read(out/"d3/summary.json")
    assert earlier["archive"] == w.archive(raw/"d3")
    twin = [x for g in v.load(raw/"d2x/batches.jsonl") for x in g["records"]]
    original = prepared(d2, twin)
    natural = {x["layout"]: x["joint_correct"] for x in s.paired(original)}
    assert natural == {x["layout"]: x["rule_joint"] for x in rule.load(out/"rule/eligibility.csv")}
    a, first = audit.verify(raw, "d4a", out, d2, twin, d3, logs)
    supplement, scores = build(a, [x for x in d3 if m.keep(x["spec"], "d4b")], original, True)
    supplement["bounds"] = ceilings(supplement, rule.load(out/"rule/compatible.csv"))
    extra = dict(coverage=scores, reconstructed=first["reconstructed"] and earlier["reconstructed"])
    v.write(out/"supplement", supplement, extra)
    result = dict(extended=extra["reconstructed"])
    if complete:
        b, second = audit.verify(raw, "d4b", out, d2, twin, d3, logs)
        fresh, scores = build(a, b, original, False)
        merged = [x for x in supplement["pairs"] if x["arm"] == "from8"] + fresh["pairs"]
        fresh["comparison"] = list(ds.shifts(merged, [("mid8", "mid4"), ("mid8", "from8")]))
        result["fresh"] = first["reconstructed"] and second["reconstructed"]
        v.write(out/"compact", fresh, dict(coverage=scores, reconstructed=result["fresh"]))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=v.TARGET/"phase3d/raw")
    cli.add_argument("--c2", type=Path, default=v.TARGET/"phase3c/raw/c2")
    cli.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    cli.add_argument("--complete", action="store_true")
    cli.add_argument("--logs", action="store_true")
    args = cli.parse_args()
    print(json.dumps(analyze(args.raw, args.c2, args.out, args.complete, args.logs), indent=2))
