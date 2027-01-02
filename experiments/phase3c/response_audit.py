"""Why did a required C2 answer fail?

Descriptive diagnostic added after the first four layouts. Count giving
the same H or J on the order reversal separately from an ungraded reply
such as a literal tag. Also compute a deliberately generous upper bound.
Even if every invalid answer were repaired for free, each already valid
choice would still have to be correct. Never use this bound as a score.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, binding_results as br

KINDS = ("correct", "wrong", "fixed_H", "fixed_J", "invalid")


def classify(points):
    """One source, one required question, one or two option orders."""
    rows = sorted(points, key=lambda x: x["order"])
    point = rows[0]
    probe, arm = point["probe"], point["arm"]
    assert probe in br.PRIMARY
    assert [r["order"] for r in rows] == ([0] if probe == "sum" else [0, 1])
    assert all(r["verified"] for r in rows)
    # The unedited reference is judged against the source. All edits,
    # even controls, face the same requested destination as the role arm.
    target = br.reference(probe, point["base"], point["swap"], arm != "base")
    tag = point["tags"][int(target == "clock") ^ point["swap"]]
    answers = [r["mapped"] if r["usable"] else None for r in rows]
    valid = [s for s in answers if s is not None]
    contradicted = any(value != target for value in valid)
    if len(valid) < len(rows):
        kind = "invalid"
    elif not contradicted:
        kind = "correct"
    elif target not in valid:
        kind = "wrong"
    else:
        assert len(rows) == 2 and rows[0]["label"] == rows[1]["label"] in ("H", "J")
        kind = "fixed_"+rows[0]["label"]
    tags = []
    if probe in ("self", "other"):
        for r in rows:
            hit = re.fullmatch(r"([XYPQ])[.!]?", r["raw"].strip().upper())
            if r["usable"] and hit and hit[1] in r["tags"]:
                tags.append(hit[1])
    return dict(layout=point["layout"], arm=arm, source=point["source"], probe=probe,
                expected=target, order0=rows[0]["raw"], order1=rows[1]["raw"] if len(rows)>1 else None,
                status=kind, valid_choices=len(valid), required_choices=len(rows),
                contradicted=contradicted, possible=not contradicted,
                name_tokens=len(tags), matching_name=sum(t == tag for t in tags))


def audit(points):
    cases = defaultdict(list)
    for x in points:
        if x["probe"] in br.PRIMARY:
            cases[x["layout"], x["arm"], x["base"], x["probe"]].append(x)
    rows = [classify(group) for group in cases.values()]
    counts, by_layout = defaultdict(list), defaultdict(list)
    for r in rows:
        counts[r["arm"], r["probe"]].append(r)
        by_layout[r["layout"], r["arm"]].append(r)
    totals = []
    for (arm, probe), group in counts.items():
        kinds = Counter(r["status"] for r in group)
        assert sum(kinds[k] for k in KINDS) == len(group)
        totals.append(dict(arm=arm, probe=probe, n=len(group), **{k: kinds[k] for k in KINDS},
                           **{k: sum(x[k] for x in group) for k in (
                               "possible", "valid_choices", "required_choices", "name_tokens", "matching_name")}))
    limits = []
    for (layout, arm), group in by_layout.items():
        baseline = by_layout[layout, "base"]
        assert len(baseline) == len(group) == 2*len(br.PRIMARY)
        limits.append(dict(layout=layout, arm=arm,
                           natural=all(x["status"] == "correct" for x in baseline),
                           possible_natural=all(x["possible"] for x in baseline),
                           possible_after=all(x["possible"] for x in group),
                           natural_conflicts=" ".join(sorted({x["probe"] for x in baseline if x["contradicted"]})),
                           arm_conflicts=" ".join(sorted({x["probe"] for x in group if x["contradicted"]}))))
    return dict(orders=rows, counts=totals, limits=limits)


def build(target):
    studies, primary = br.build(target)
    tables = audit(studies["points"])
    assert [len(tables[k]) for k in ("orders", "counts", "limits")] == [2880, 90, 240]
    assert all(x["n"] == 32 for x in tables["counts"])
    sample = [x for x in tables["limits"] if x["arm"] == "role"]
    assert sum(x["natural"] for x in sample) == primary["primary"]["natural"]
    possible = sum(x["possible_natural"] for x in sample)
    bound = sum(x["possible_natural"] and x["possible_after"] for x in sample)
    assert primary["primary"]["by_arm"]["role"] <= bound <= possible
    return tables, dict(defined_after_layouts=4, n=len(sample), baseline_ceiling=possible,
                        role_ceiling=bound)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--target", type=Path, default=v.TARGET)
    args.add_argument("--out", type=Path)
    opt = args.parse_args()
    tables, summary = build(opt.target)
    v.write(opt.out or opt.target/"phase3c/tables/response_audit", tables, summary)
    print(summary)
