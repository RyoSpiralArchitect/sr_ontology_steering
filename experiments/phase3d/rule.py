"""Bounds on an unmeasured format, with the original joint criterion kept separate."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import arms as a, measure as m, score as s


def load(path):
    with path.open(encoding="utf-8", newline="") as f:
        return [dict((k, {"True": True, "False": False}.get(x, x)) for k, x in r.items())
                for r in csv.DictReader(f)]


def unedited(out):
    by = {x["layout"]: x for x in load(out/"d2/layouts.csv")}
    comparison = v.read(out/"d2x/summary.json")["checks"]["free"]
    assert comparison["same_ids"] == comparison["same_steps"] == comparison["same_decode"] == 256
    for r in load(out/"d2x/layouts.csv"):
        prior = by.pop(r["layout"])
        assert r["free"] == prior["K_correct"]
        assert r["rule"] == (r["free"] if r["phrase"] == "called" else r["word"])
        assert (r["free"] and prior["name_correct"]) == prior["joint_correct"]
        yield dict(layout=r["layout"], **{k: prior[k] for k in s.FLAGS},
                   name=prior["name_correct"], free=r["free"], word=r["word"], rule=r["rule"],
                   **{k+"_joint": r[k] and prior["name_correct"] for k in ("free", "word", "rule")})
    assert not by


def intervals(rows, layouts):
    earlier = {r["layout"]: r for r in rows}
    keys = set()
    for r in layouts:
        layout = r["layout"]
        assert (layout, r["arm"]) not in keys
        keys.add((layout, r["arm"]))
        x = earlier[layout]
        assert r["phrase"] == x["phrase"]
        if r["phrase"] == "called":
            observed = r["joint_hit"]
            unknown = False
        else:
            assert r["phrase"] == "labeled"
            observed = False
            unknown = x["rule_joint"] and r["name_hit"]
        assert not observed or x["rule_joint"] and r["name_hit"]
        yield dict(arm=r["arm"], layout=layout, **{k: r[k] for k in s.FLAGS},
                   original_joint=r["joint_hit"], unedited=x["rule_joint"], name_hit=r["name_hit"],
                   measured=observed, unknown_possible=unknown, upper=observed or unknown)


def limits(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    assert set(by) == set(a.ARMS)
    for arm in a.ARMS:
        group = by[arm]
        assert len(group) == 32
        possible = [r for r in group if r["upper"]]
        known = [r for r in group if r["measured"]]
        assert len(possible) == len(known) + sum(r["unknown_possible"] for r in group)
        yield dict(arm=arm, n=len(group), main=sum(r["original_joint"] for r in group),
                   measured_called=len(known), unknown_labeled=len(possible)-len(known),
                   lower=len(known), upper=len(possible), ceiling_meets_coverage=m.broad(possible))


def analyze(out, edited):
    natural = list(unedited(out))
    assert len(natural) == 32
    summary = {}
    for test in ("free", "word", "rule"):
        selected = [x for x in natural if x[test+"_joint"]]
        summary[test] = dict(complete=len(selected), groups=m.balance(selected), broad=m.broad(selected))
    tables = dict(eligibility=natural)
    if edited:
        rows = list(intervals(natural, load(out/"d3/layouts.csv")))
        tables.update(compatible=rows, bounds=list(limits(rows)))
    v.write(out/"rule", tables, summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    cli.add_argument("--edited", action="store_true")
    args = cli.parse_args()
    print(json.dumps(analyze(args.out, args.edited), indent=2))
