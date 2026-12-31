"""Tighten the recorded-norm bounds under the additional K/V arithmetic model."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, binding_audit as proof, distributions
from experiments.phase3c import projection_caps, reach


def movement(d, applied, dose, cap):
    """Use the distance between realized and intended displacements."""
    low, high = reach.movement(d, applied, dose)
    dl, dh = reach.spread(d, reach.F64)
    ml, _ = reach.spread(applied)
    factor = (1+reach.U)*(1+F(1, 2048))-1
    error = factor*(cap+dose*dh)+F(1403, 2**25)
    lower = dose/2 + min((ml*ml-error*error)/(2*dose*q*q) for q in (dl, dh))
    assert lower <= high
    return max(low, lower), high


def bounds(item, d, cap):
    audit = item["audit"]
    for row in reach.analyze(audit, d):
        arm, lo, hi = row["arm"], row["r_low"], row["r_high"]
        f, c = [movement(d, size, reach.DOSES[arm], cap) for size in audit["applied"][arm]]
        after_low, after_high = lo-f[1]-c[1], hi-f[0]-c[0]
        assert row["after_low"] <= after_low <= after_high <= row["after_high"]
        yield dict(key=item["spec"]["key"], layout=item["spec"]["layout"], arm=arm,
                   r_low=lo, r_high=hi, fish_low=f[0], fish_high=f[1], clock_low=c[0], clock_high=c[1],
                   after_low=after_low, after_high=after_high)


def events(records):
    assert len(records) == 17
    def state(factor):
        if factor*a > hi:
            return "both_beyond"
        if factor*b < lo:
            return "both_short"
        return "undecided"

    lo, hi = min(r["r_low"] for r in records), max(r["r_high"] for r in records)
    assert lo > 0
    a = min(min(r["fish_low"], r["clock_low"]) for r in records)
    b = max(max(r["fish_high"], r["clock_high"]) for r in records)
    post = [min(r["after_low"] for r in records), max(r["after_high"] for r in records)]
    return dict(pre_min=lo, pre_max=hi, shift_min=a, shift_max=b,
                post_min=post[0], post_max=post[1],
                order="reversed" if post[1] < 0 else "kept" if post[0] > 0 else "undecided",
                midpoint=state(2), donor=state(1))


def observed(record):
    words = {(x["arm"], x["base"]): v.free_noun(x) for x in record["replies"]}
    original = [words["base", i] for i in range(2)] == ["fish", "clock"]
    for score in distributions.comparisons(record):
        arm = score["arm"]
        if arm in reach.DOSES:
            hit = [words[arm, i] for i in range(2)] == ["clock", "fish"]
            yield arm, dict(S=score["S"], crossed=score["reversed"], closer=score["both_closer"],
                            both_conditions=score["both_conditions"], correct_base=original,
                            noun_target=hit, noun_hit=original and hit)


def compare(records, d, cap):
    raw, groups, free = [], defaultdict(list), {}
    for item in records:
        spec = item["spec"]
        key = spec["layout"]
        for row in bounds(item, d, cap):
            groups[key, row["arm"]].append(row)
            raw.append(reach.display(row))
        if spec["probe"] == "free":
            assert key not in free
            free[key] = dict(observed(item))
    rows = []
    for (layout, arm), group in groups.items():
        labels = events(group)
        rows.append(dict(layout=layout, tags=layout.split("/")[0], arm=arm,
                         **reach.display(labels), **free[layout][arm]))
    return raw, rows


def summarize(rows):
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["tags"], r["arm"]].append(r)
    for (tags, arm), group in by_arm.items():
        assert len({x["layout"] for x in group}) == len(group) == 8
        yield dict(tags=tags, arm=arm, n=len(group),
                   **{key+"_"+val: sum(x[key] == val for x in group)
                      for key, values in (("order", ("reversed", "kept", "undecided")),
                                         ("midpoint", ("both_beyond", "both_short", "undecided")),
                                         ("donor", ("both_beyond", "both_short", "undecided")))
                      for val in values},
                   **{k: sum(x[k] for x in group) for k in ("crossed", "closer", "both_conditions",
                                                          "correct_base", "noun_target", "noun_hit")},
                   crossed_without_full_reach=sum(x["crossed"] and x["donor"] == "both_short" for x in group),
                   switched_without_cross=sum(x["order"] == "reversed" and not x["crossed"] for x in group))


def build(target):
    data = target/"phase3c/raw/c2"
    records = v.load(data/"rows.jsonl")
    _, reliable, *_ = proof.validate(data, target, records)
    assert all(reliable.values())
    receipt = v.read(data.parents[1]/"checks/c2-cap.json")
    cap = projection_caps.verify(receipt, v.ROOT/"experiments/separator/weights.sha256", v.read(data/"meta.json"))
    d = v.read(data/"fit.json")["vectors"]["role"]["norm"]
    raw, rows = compare(records, d, cap)
    counts = list(summarize(rows))
    assert len(raw) == 816 and len(rows) == 48 and len(counts) == 6
    return dict(bounds=raw, comparisons=rows, counts=counts), dict(stack_norm_upper=cap,
                supplement=True, layouts=16, doses=list(reach.DOSES))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--target", type=Path, default=v.TARGET)
    args.add_argument("--out", type=Path)
    opt = args.parse_args()
    tables, summary = build(opt.target)
    v.write(opt.out or opt.target/"phase3c/tables/cap_effects", tables, summary)
    print(summary)
