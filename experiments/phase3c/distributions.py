"""Descriptive comparison of the two first-token distributions in a C2 pair."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, axes, binding as b, binding_audit as proof

FIRST = "XY/0/0/shared"
EPS = 1e-10
SCORES = ("natural_J", "own", "crossed", "S", "gain_fish", "gain_clock")
FLAGS = ("reversed", "both_closer", "both_conditions")
GROUPS = {"all": 16, "first": 1, "remaining": 15, "PQ": 8}


def contrast(baseline, changed):
    """Inputs ordered by source (fish, clock), each pair (own KL, opposite KL)."""
    (f, g), (c, h) = changed
    assert all(math.isfinite(x) and x >= -EPS for pair in (*baseline, *changed) for x in pair)
    assert baseline[0][0] == baseline[1][0] == 0
    natural = baseline[0][1] + baseline[1][1]
    own, crossed = f + c, g + h
    change = own - crossed
    gains = baseline[0][1] - g, baseline[1][1] - h
    reverse, closer = change > EPS, min(gains) > EPS
    return dict(natural_J=natural, own=own, crossed=crossed, S=change,
                gain_fish=gains[0], gain_clock=gains[1], reversed=reverse,
                both_closer=closer, both_conditions=reverse and closer)


def comparisons(record):
    spec = record["spec"]
    info = {k: spec[k] for k in ("key", "layout", "tags", "probe", "order")}
    rows = {(r["arm"], r["base"]): (r["kl_from_self"], r["kl_from_other"])
            for r in record["replies"]}
    assert len(rows) == len(record["replies"]) == len(b.ARMS)*2
    for i in range(2):
        assert rows["self", i] == rows["base", i]
        assert rows["both", i] == rows["base", 1-i][::-1]
        assert rows["selector", i] == rows["tail", 1-i][::-1]
    pairs = {a: (rows[a, 0], rows[a, 1]) for a in b.ARMS}
    scores = {a: contrast(pairs["base"], pair) for a, pair in pairs.items()}
    assert scores["base"]["S"] == -scores["both"]["S"] == -scores["base"]["natural_J"]
    assert scores["selector"]["S"] == -scores["tail"]["S"]
    for arm, result in scores.items():
        yield dict(**info, arm=arm, **result)


def average(group):
    expected = [0] if group[0]["probe"] in ("free", "sum", "execute") else [0, 1]
    assert sorted(x["order"] for x in group) == expected
    return {**{k: statistics.fmean(x[k] for x in group) for k in SCORES},
            **{k: all(x[k] for x in group) for k in FLAGS}}


def grouped(rows):
    by_layout = defaultdict(list)
    for r in rows:
        by_layout[r["layout"], r["tags"], r["probe"], r["arm"]].append(r)
    for (layout, tags, probe, arm), items in by_layout.items():
        yield dict(layout=layout, tags=tags, probe=probe, arm=arm, orders=len(items),
                   **average(items))


def interactions(rows):
    by_arm = defaultdict(dict)
    for r in rows:
        by_arm[r["layout"], r["tags"], r["probe"]][r["arm"]] = r
    for (layout, tags, probe), arms in by_arm.items():
        all_, front, tail, base = [arms[a] for a in ("role", "role_selector", "role_tail", "base")]
        delta = math.fsum([all_["S"], -front["S"], -tail["S"], base["S"]])
        joint = all_["both_conditions"]
        first, rest = front["both_conditions"], tail["both_conditions"]
        yield dict(layout=layout, tags=tags, probe=probe, role=joint, selector=first,
                   tail=rest, combined_only=joint and not (first or rest),
                   interaction=delta, positive=delta > EPS, negative=delta < -EPS)


def summarize(rows, flags, scores, per_arm):
    groups = defaultdict(list)
    for r in rows:
        partitions = ["all", "first" if r["layout"] == FIRST else "remaining"]
        if r["tags"] == "PQ":
            partitions.append("PQ")
        for subset in partitions:
            groups[subset, r["probe"], r.get("arm")].append(r)
    for (subset, probe, arm), group in groups.items():
        assert len({x["layout"] for x in group}) == len(group) == GROUPS[subset]
        assert bool(arm) == per_arm
        yield dict(subset=subset, probe=probe, **(dict(arm=arm) if per_arm else {}), n=len(group),
                   **{k: sum(x[k] for x in group) for k in flags},
                   **{k: statistics.fmean(x[k] for x in group) for k in scores})


def build(target):
    data = target/"phase3c/raw/c2"
    records = v.load(data/"rows.jsonl")
    assert records[0]["spec"]["layout"] == FIRST
    checks, reliable, *_ = proof.validate(data, target, records)
    mirror = list(axes.mirrors(records))
    assert len(checks) == 1088 and all(reliable.values())
    assert len(mirror) == 544 and all(x["match"] for x in mirror)
    pairs = [row for record in records for row in comparisons(record)]
    layouts = list(grouped(pairs))
    effects = list(interactions(layouts))
    counts = list(summarize(layouts, FLAGS, SCORES, True))
    summary = list(summarize(effects, ("role", "selector", "tail", "combined_only", "positive",
                                       "negative"), ("interaction",), False))
    assert [len(t) for t in (pairs, layouts, effects, counts, summary)] == [4080, 2400, 160, 600, 40]
    return (dict(by_order=pairs, layouts=layouts, interactions=effects, counts=counts, joint=summary),
            dict(defined_after=FIRST, tolerance=EPS, layouts=GROUPS, checked_KL_pairs=len(checks)+len(mirror)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    tables, report = build(args.target)
    v.write(args.out or args.target/"phase3c/tables/distributions", tables, report)
    print(report)
