"""Paired prefix discrimination from archived C2 statistics, without inference."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, binding as b, binding_audit as proof, precision

AXES = ("window", "projection", "span")


def cross_fit(views):
    """For each family keep every pair external to its own estimator."""
    assert len(views) == 16
    for start in range(0, 16, 4):
        fit = [v for i, v in enumerate(views) if i//4 != start//4]
        assert len(fit) == 12
        direction = [math.fsum(xs)/12 for xs in zip(*fit)]
        length = math.hypot(*direction)
        for i in range(start, start+4):
            observed = views[i]
            assert len(observed) == len(direction)
            yield (math.hypot(*observed), length, math.fsum(x*y for x, y in zip(observed, direction)))


def train(data, info):
    assert sys.byteorder == "little"
    views = [memoryview(buf).cast("f") for buf in proof.blocks(data/"deltas.npy", info)]
    out = [[[] for _ in range(64)] for _ in range(16)]
    for j in range(64):
        for a, end in ((0, 1), (1, 30)):
            lo, hi = (30*j+a)*1024, (30*j+end)*1024
            for i, stats in enumerate(cross_fit([arr[lo:hi] for arr in views])):
                out[i][j].append(stats)
    return out


def pool(values):
    """Accumulate the original dot products before computing the cosines."""
    assert len(values) == 64
    parts = defaultdict(list)
    for j, pair in enumerate(values):
        assert len(pair) == 2
        lo = j//8*4
        for n, observation in enumerate(pair):
            for key in product(("all", f"{lo:02}-{lo+3:02}"), ("both", "kv"[j%2]),
                               ("both", ("selector", "tail")[n])):
                parts[key].append(observation)
    assert len(parts) == 81 and len(parts["all", "both", "both"]) == 128
    out = {}
    for key, items in parts.items():
        natural, direction, dots = zip(*items)
        dot = math.fsum(dots)
        denom = math.hypot(*natural)*math.hypot(*direction)
        if not denom:
            assert not dot
        out[key] = (dot, dot/denom if denom else None)
    return out


def decide(pair, scores):
    """Inputs stored in role order. First convert to tag order."""
    swap = pair["swap"]
    assert swap in (0, 1) and pair["reverse"] in (0, 1)
    assert pair["selectors"][0] == pair["tags"][swap]
    diffs = [(-1)**swap * x for x, _ in scores]
    guesses = {0 if x > 0 else 1 if x < 0 else None for x in diffs}
    tags = pair["tags"]
    guess = next(iter(guesses)) if len(guesses) == 1 else None
    reason = "mixed" if len(guesses) > 1 else ("tie" if guess is None else "decided")
    cosines = [y for _, y in scores if y is not None]
    assert all(math.isfinite(x) for x in diffs)
    assert all(abs(y) <= 1+1e-5 for y in cosines)
    return dict(observations=len(scores), tag0_minus_tag1_min=min(diffs), tag0_minus_tag1_max=max(diffs),
                average_cos=statistics.fmean(cosines) if cosines else None,
                undefined_cos=len(scores)-len(cosines), status=reason,
                prediction=tags[guess] if guess is not None else None, truth=tags[swap],
                correct=guess == swap, above_band=guess == swap and len(cosines) == len(scores)
                and min(cosines) > 1e-5, first_tag=guess == 0, first_mention=guess == pair["reverse"])


def readout(split, pair, observations):
    results = [pool(x) for x in observations]
    for key in results[0]:
        yield dict(split=split, layout=pair["layout"], tags=pair["tags"], frame=pair["frame"],
                   swap=pair["swap"], reverse=pair["reverse"], **dict(zip(AXES, key)),
                   **decide(pair, [item[key] for item in results]))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in ("split", *AXES))].append(r)
    for (split, *key), group in groups.items():
        assert len(group) == len({x["layout"] for x in group}) == 16
        assert sum(x["swap"] for x in group) == sum(x["swap"] == x["reverse"] for x in group) == 8
        values = [x["average_cos"] for x in group if x["average_cos"] is not None]
        yield dict(split=split, **dict(zip(AXES, key)), n=len(group),
                   **{col: sum(x[col] for x in group) for col in
                      ("correct", "above_band", "first_tag", "first_mention")},
                   ties=sum(x["status"] == "tie" for x in group),
                   inconsistent=sum(x["status"] == "mixed" for x in group),
                   defined_layouts=len(values), median_cos=statistics.median(values) if values else None,
                   min_cos=min(values, default=None), max_cos=max(values, default=None))


def by_family(data, info):
    pairs = info["training"]
    plans = list(b.layouts(True))
    assert len(pairs) == len(plans) == 16
    for spec, expected in zip(pairs, plans):
        assert all(spec[k] == val for k, val in expected.items())
    contrasts = train(data, info)
    return [x for i, pair in enumerate(pairs) for x in readout("cross_fit", pair, [contrasts[i]])]


def evaluation(data, info, records):
    probe = precision.read(data, info)
    groups = defaultdict(list)
    for r in records:
        proof.geometry(r, info["vectors"]["role"]["site_norm"], probe)
        groups[r["spec"]["layout"]].append(r["audit"]["natural"])
    for pair in b.layouts(False):
        observed = groups[pair["layout"]]
        assert len(observed) == 17
        yield from readout("evaluation", pair, observed)


def build(target):
    data = target/"phase3c/raw/c2"
    info = v.read(data/"fit.json")
    proof.check_fit(info)
    records = v.load(data/"rows.jsonl")
    proof.designs(info, records)
    rows = by_family(data, info) + list(evaluation(data, info, records))
    totals = list(summarize(rows))
    assert len(rows) == 2592 and len(totals) == 162
    return dict(decisions=rows, counts=totals), dict(n=16, defined_during_run=True,
        full_window=[r for r in totals if r["window"] == "all" and r["projection"] == "both"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--target", type=Path, default=v.TARGET)
    args.add_argument("--out", type=Path)
    opt = args.parse_args()
    tables, summary = build(opt.target)
    v.write(opt.out or opt.target/"phase3c/tables/pair_readout", tables, summary)
    print(summary)
