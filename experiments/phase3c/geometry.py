"""Descriptive decomposition of the 16 task-free contrasts. Standard library only."""
import argparse
import collections
import itertools
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import binding as b, audit as v, binding_audit as proof, precision

FACTORS = ("role", "tag", "mention", "interaction")


def component(a, c, d, e):
    """Energy by factor for one template. Inputs ordered by swap, then reverse."""
    factors = [
        [(w+x+y+z)/4 for w, x, y, z in zip(a, c, d, e)],
        [(w+x-y-z)/4 for w, x, y, z in zip(a, c, d, e)],
        [(w-x-y+z)/4 for w, x, y, z in zip(a, c, d, e)],
        [(w-x+y-z)/4 for w, x, y, z in zip(a, c, d, e)],
    ]
    energies = {name: math.fsum(t*t for t in values) for name, values in zip(FACTORS, factors)}
    original = math.fsum(x*x for row in (a, c, d, e) for x in row) / 4
    assert math.isclose(sum(energies.values()), original, rel_tol=1e-10, abs_tol=1e-12)
    return factors[0], energies


def slices(views):
    for j in range(64):
        for span, lo, hi in (("selector", 0, 1), ("tail", 1, 30)):
            beg, end = (30*j+lo)*1024, (30*j+hi)*1024
            means, tables = [], []
            for t in range(0, 16, 4):
                mean, energy = component(*(arr[beg:end] for arr in views[t:t+4]))
                means.append(mean)
                tables.append(energy)
            for i, t in enumerate(b.TRAIN):
                held = means[i]
                other = [sum(x)/3 for x in zip(*(values for k, values in enumerate(means) if k != i))]
                yield dict(family=t, layer=j//2, projection="kv"[j % 2], span=span,
                           **tables[i], fit=math.fsum(x*x for x in other),
                           dot=math.fsum(x*y for x, y in zip(held, other)))


def collapse(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        for key in itertools.product((r["family"], "pooled"), (r["span"], "both"),
                                     ((r["layer"], r["projection"]), ("all", "both"))):
            groups[key].append(r)
    for (family, span, (i, p)), group in groups.items():
        total = {k: math.fsum(r[k] for r in group) for k in (*FACTORS, "fit", "dot")}
        energy = sum(total[k] for k in FACTORS)
        # For pooled rows, concatenate the four leave-one-family-out comparisons.
        denom = math.sqrt(total["role"]*total["fit"])
        yield dict(family=family, layer=i, projection=p, span=span, energy=energy,
                   **{name+"_fraction": total[name]/energy if energy else None for name in FACTORS},
                   held_norm=math.sqrt(total["role"]), fit_norm=math.sqrt(total["fit"]),
                   cosine=total["dot"]/denom if denom else None)


def heldout(records, info, replica=None):
    groups = collections.defaultdict(list)
    for r in records:
        spec = r["spec"]
        source, _ = proof.geometry(r, info["vectors"]["role"]["site_norm"], replica)
        for x in source:
            for i, p in ((x["layer"], x["projection"]), ("all", "both")):
                for span in (x["span"], "both"):
                    key = (spec["layout"], i, p, span)
                    groups[key, spec["key"]].append(x)
    merged = collections.defaultdict(list)
    for (key, _), group in groups.items():
        merged[key].append(proof.aggregate(group))
    for (layout, layer, proj, span), rows in merged.items():
        assert len(rows) == 17
        angles = [r["cosine"] for r in rows if r["cosine"] is not None]
        ratios = [r["norm_ratio"] for r in rows if r["norm_ratio"] is not None]
        yield dict(layout=layout, layer=layer, projection=proj, span=span, n=len(angles),
                   mean_cos=statistics.fmean(angles) if angles else None,
                   range_cos=max(angles)-min(angles) if angles else None,
                   mean_norm_ratio=statistics.fmean(ratios) if ratios else None)


def build(dataset):
    info = v.read(dataset/"fit.json")
    proof.check_fit(info)
    assert sys.byteorder == "little"
    fit = info["training"]
    assert [(r["tags"], r["swap"], r["reverse"]) for r in fit] == list(
        itertools.product(b.TRAIN, range(2), range(2)))
    views = [memoryview(buf).cast("f") for buf in proof.blocks(dataset/"deltas.npy", info)]
    train = list(collapse(slices(views)))
    del views
    records = v.load(dataset/"rows.jsonl")
    proof.designs(info, records)
    test = list(heldout(records, info, precision.read(dataset, info)))
    assert len(train) == 5*65*3 and len(test) == 16*65*3
    summary = {}
    for span in ("selector", "tail", "both"):
        subset = [r for r in train if r["layer"] == "all" and r["span"] == span]
        pool, = [r for r in subset if r["family"] == "pooled"]
        new = [r for r in test if r["layer"] == "all" and r["span"] == span]
        assert len(new) == 16
        summary[span] = dict(fractions={k: pool[k+"_fraction"] for k in FACTORS},
                             heldout={r["family"]: r["cosine"] for r in subset},
                             test_median_cosine=statistics.median(r["mean_cos"] for r in new),
                             test_positive=sum(r["mean_cos"] > 0 for r in new),
                             test_median_ratio=statistics.median(r["mean_norm_ratio"] for r in new))
    return dict(training=train, evaluation=test), summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    tables, summary = build(args.target/"phase3c/raw/c2")
    v.write(args.out or args.target/"phase3c/tables/geometry", tables, summary)
    print(summary)
