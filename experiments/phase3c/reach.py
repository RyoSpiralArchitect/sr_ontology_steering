"""Bounds on the actual C2 K/V axis using distances and nearest rounding."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, binding as b, binding_audit as proof
from experiments.phase3c import distributions as dist

DOSES = {"half": F(1, 2), "role": F(1), "double": F(2)}
LENGTH = 64*30*1024
U = F(1, 2**24)
EPS = F(1, 500)
F64 = F(1, 10**8)
assert 1403**2 >= LENGTH
assert 30724*U/(1-30724*U) < F(184, 100000) < EPS
assert F(LENGTH+4, 2**53-LENGTH-4) < F(3, 10**10)


def spread(length, error=EPS):
    assert length >= 0 and math.isfinite(length)
    return F(length)*(1-error), F(length)*(1+error)


def separation(d, natural, dot):
    """Enclose the signed pre-edit gap. dot sums the stored pieces exactly."""
    lo, hi = spread(d, F64)
    assert lo > 0
    _, top = spread(natural)
    slack = EPS*top*hi
    endpoints = [p/(q*q) for p in (dot-slack, dot+slack) for q in (lo, hi)]
    return min(endpoints), max(endpoints)


def movement(d, applied, dose):
    """Enclose one signed projection, in units of D."""
    assert dose in DOSES.values()
    dl, dh = spread(d, F64)
    assert dl > 0
    ml, mh = spread(applied)
    e = U*(1403*65504 + dose*dh)
    lower = max(F(0), (ml*ml/2-mh*e)/(dose*dh*dh))
    upper = mh/dl
    assert lower <= upper
    return lower, upper


def analyze(audit, d):
    applied = audit["applied"]
    assert applied["both"][0] == applied["both"][1]
    pieces = [F(x[2]) for pair in audit["natural"] for x in pair]
    assert len(pieces) == 128
    dot = sum(pieces)
    lo, hi = separation(d, applied["both"][0], dot)
    for name, dose in DOSES.items():
        fish, clock = [movement(d, size, dose) for size in applied[name]]
        low, high = lo-fish[1]-clock[1], hi-fish[0]-clock[0]
        assert low <= high
        yield dict(arm=name, r=dot/(F(d)**2), r_low=lo, r_high=hi,
                   fish_low=fish[0], fish_high=fish[1], clock_low=clock[0], clock_high=clock[1],
                   after_low=low, after_high=high, between=lo > 1 and hi < 2,
                   both_short=max(fish[1], clock[1]) < lo,
                   same_order=low > 0, reversed_order=high < 0)


def display(row):
    return {k: float(x) if isinstance(x, F) else x for k, x in row.items()}


def layout_bounds(table):
    assert len(table) == 17
    return dict(r_min=min(x["r"] for x in table), r_max=max(x["r"] for x in table),
                r_low=min(x["r_low"] for x in table), r_high=max(x["r_high"] for x in table),
                after_low=min(x["after_low"] for x in table), after_high=max(x["after_high"] for x in table),
                **{k: all(x[k] for x in table) for k in ("between", "both_short",
                                                          "same_order", "reversed_order")})


def compare(records, d):
    blocks, layouts, by_order = defaultdict(list), [], {}
    for item in records:
        spec = item["spec"]
        context = spec["layout"]
        for x in analyze(item["audit"], d):
            blocks[context, x["arm"]].append(dict(key=spec["key"], layout=context, **x))
        if spec["probe"] == "free":
            assert context not in by_order
            by_order[context] = {x["arm"]: x for x in dist.comparisons(item)}
    for layout, free in by_order.items():
        assert len(free) == len(b.ARMS)
        details = {a: layout_bounds(blocks[layout, a]) for a in DOSES}
        half, single, double = [details[a] for a in DOSES]
        ok1 = single["between"] and single["both_short"] and half["same_order"]
        ok2 = double["reversed_order"]
        normal, high = free["role"], free["double"]
        ok3 = normal["both_closer"] and not normal["reversed"] and high["both_conditions"]
        layouts.append(dict(layout=layout, predicted=layout.startswith("PQ/1/"),
                            original_low=single["r_low"], original_high=single["r_high"],
                            half_low=half["after_low"], half_high=half["after_high"],
                            one_low=single["after_low"], one_high=single["after_high"],
                            double_low=double["after_low"], double_high=double["after_high"],
                            below_donor=single["both_short"], half_kept=half["same_order"],
                            one_reversed=single["reversed_order"], double_reversed=ok2,
                            one_S=normal["S"], one_closer=normal["both_closer"],
                            double_S=high["S"], double_closer=high["both_closer"],
                            prediction1=ok1, prediction2=ok2, prediction3=ok3, all_three=ok1 and ok2 and ok3))
    assert len(blocks) == 3*len(layouts)
    return [display(x) for group in blocks.values() for x in group], [display(x) for x in layouts]


def build(target):
    data = target/"phase3c/raw/c2"
    records = v.load(data/"rows.jsonl")
    _, reliable, *_ = proof.validate(data, target, records)
    assert all(reliable.values())
    d = v.read(data/"fit.json")["vectors"]["role"]["norm"]
    rows, layouts = compare(records, d)
    assert len(rows) == 816 and len(layouts) == 16
    assert [r["predicted"] for r in layouts] == 12*[False]+4*[True]
    keys = ("prediction1", "prediction2", "prediction3", "all_three")
    summary = {k: sum(x[k] for x in layouts if x["predicted"]) for k in keys}
    return dict(bounds=rows, comparisons=layouts), dict(predicted_before_reading=4, passes=summary, d=d)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--target", type=Path, default=v.TARGET)
    args.add_argument("--out", type=Path)
    opt = args.parse_args()
    tables, summary = build(opt.target)
    v.write(opt.out or opt.target/"phase3c/tables/reach", tables, summary)
    print(summary)
