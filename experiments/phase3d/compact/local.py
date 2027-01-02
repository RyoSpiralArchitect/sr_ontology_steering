"""Inspect the two-window comparison on each recipient with explicit cross-run checks."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.phase3c import audit as v
from experiments.phase3d import rule
from experiments.phase3d.compact.masks import FIRST

SELECTED = "XY/called/1/1/native"


def match(out):
    prefix = {r["key"]: r for r in rule.load(out/"d4b/prefix.csv")}
    assert len(prefix) == 352
    seen = defaultdict(dict)
    for r in rule.load(out/"d4b/comparison.csv"):
        if r["mode"] == "previous_base":
            p = prefix[r["key"]]
            ref = seen[p["layout"], r["source"]]
            assert r["key"] not in ref
            ref[r["key"]] = p["matches_all"] and r["same_ids"] and r["same_logits"] and r["same_steps"]
    assert len(seen) == 64
    for (layout, _), results in seen.items():
        assert len(results) == (9 if "/labeled/" in layout else 13)
    return {k: all(x.values()) for k,x in seen.items()}


def load(out, panel):
    data = rule.load(out/panel/"sides.csv")
    by = {(x["layout"], x["source"], x["arm"]): x for x in data}
    assert len(by) == len(data)
    return by


def comparison(early, later, union, ok):
    eligible = all(x["joint_eligible"] for x in (early, later, union))
    a = eligible and early["kinds_only"]
    b = eligible and later["names_only"]
    both = eligible and union["joint_hit"]
    controls = eligible and all(x["unchanged_controls"] for x in (early, later, union))
    matched = a and b and both
    assert not matched or controls
    return dict(eligible=eligible, comparable=ok, admitted=eligible and ok, kinds_only=a, names_only=b,
                singles=a and b, union=both, controls=controls, observed=matched, verified=matched and ok)


def evaluate(out, panel):
    short = panel == "local"
    span = "supplement" if short else panel
    left = load(out, span)
    right = load(out, "compact") if short else left
    same = match(out) if short else {}
    directory = {"local":"compact", "supplement":"supplement", "dissociation":"d3"}[panel]
    clean = v.read(out/directory/"summary.json")["reconstructed"]
    if short:
        clean = clean and v.read(out/"supplement/summary.json")["reconstructed"]
    reference = {(x["layout"],x["source"]):x for x in rule.load(out/span/"steps.csv") if x["start"]=="8"}
    assert len(reference)==64
    sides = []
    for (layout, source), ref in sorted(reference.items()):
        ok = clean and (not short or same[layout,source])
        a = left[layout,source,"band8"]
        b = left[layout,source,"band12" if short else "from12"]
        ab = right[layout,source,"mid8" if short else "from8"]
        result = comparison(a,b,ab,ok)
        if not short:
            assert ref["double"] == result["observed"]
        part = "pilot" if layout==FIRST else "selected" if layout==SELECTED else "other"
        sides.append(dict(panel=panel, layout=layout, part=part, source=source, **result))
    return sides


def aggregate(data):
    fields = [k for k,x in data[0].items() if type(x) is bool]
    for part in ("pilot", "selected", "other", "after_pilot", "all"):
        group = [r for r in data if part in ("all",r["part"]) or (part=="after_pilot" and r["part"]!="pilot")]
        for unit in ("fish", "clock", "both_sources", "reciprocal"):
            sample = group if unit=="both_sources" else [x for x in group if x["source"]==unit]
            if unit == "reciprocal":
                pairs = defaultdict(list)
                for x in group:
                    pairs[x["layout"]].append(x)
                assert all(len(pair)==2 for pair in pairs.values())
                sample = [{k:all(x[k] for x in pair) for k in fields} for pair in pairs.values()]
            yield dict(panel=data[0]["panel"], part=part, unit=unit, n=len(sample),
                       **{k:sum(r[k] for r in sample) for k in fields})


def analyze(out):
    sides, counts = [], []
    for label in ("dissociation", "supplement", "local"):
        group = evaluate(out, label)
        sides.extend(group)
        counts.extend(aggregate(group))
    v.write(out/"local", dict(sides=sides, counts=counts), dict(selected=SELECTED, original=FIRST))
    return [x for x in sides if x["panel"]=="local" and x["layout"]==SELECTED]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    args = cli.parse_args()
    print(analyze(args.out))
