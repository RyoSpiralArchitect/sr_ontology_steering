"""Descriptive pre-C2 contrasts for role, option order and mixed reference swaps."""
import argparse
from collections import defaultdict
from itertools import combinations, product
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, binding as b, binding_results as results

# The four signs are independent within each of four evaluation strata.
SIGNS = ("role", "tag", "mention", "order")
BASIS = [names for n in range(5) for names in combinations(SIGNS, n)]
STRATA = ("arm", "probe", "tags", "frame")


def signs(x):
    return dict(role=(-1)**x["base"], tag=(-1)**x["swap"],
                mention=(-1)**(x["swap"]+x["reverse"]), order=(-1)**x["order"])


def terms(x):
    z = signs(x)
    return {"_".join(names) or "mean": math.prod(z[k] for k in names) for names in BASIS}


def coefficients(rows):
    assert len(rows) == 16
    assert {tuple(signs(r).values()) for r in rows} == set(product((1, -1), repeat=4))
    basis = [terms(r) for r in rows]
    values = [r["margin"] for r in rows]
    coeff = {k: statistics.fmean(m*x[k] for m, x in zip(values, basis)) for k in basis[0]}
    for margin, x in zip(values, basis):
        assert math.isclose(math.fsum(x[k]*a for k, a in coeff.items()), margin,
                            rel_tol=1e-10, abs_tol=1e-10)
    power = statistics.fmean(m*m for m in values)
    assert math.isclose(math.fsum(x*x for x in coeff.values()), power, rel_tol=1e-10, abs_tol=1e-10)
    return dict(n=len(rows), usable=sum(x["usable"] for x in rows),
                verified=sum(x["verified"] for x in rows), **coeff, mean_square=power)


def balance(points):
    cells = defaultdict(list)
    for r in points:
        if r["probe"] in b.CHOICES:
            cells[tuple(r[k] for k in STRATA)].append(r)
    for key, group in cells.items():
        yield {**dict(zip(STRATA, key)), **coefficients(group)}


def collapse(rows):
    group = defaultdict(list)
    names = list(terms(dict(base=0, swap=0, reverse=0, order=0)))
    for r in rows:
        group[r["arm"], r["probe"]].append(r)
    for (arm, probe), g in group.items():
        assert len({(r["tags"], r["frame"]) for r in g}) == len(g) == 4
        item = dict(arm=arm, probe=probe, n=sum(r["n"] for r in g),
                    usable=sum(r["usable"] for r in g), verified=sum(r["verified"] for r in g))
        for name in names:
            vals = [r[name] for r in g]
            item[name] = statistics.fmean(vals)
            item[name+"_min"] = min(vals)
            item[name+"_max"] = max(vals)
        yield item


def mirrors(records):
    for record in records:
        x = record["spec"]
        lookup = {(r["arm"], r["base"]): r for r in record["replies"]}
        for side in range(2):
            left, right = lookup["selector", side], lookup["tail", 1-side]
            # KL references differ because these start from opposite prompts.
            row = v.compare(x["key"], left, right, "complement")
            yield dict(layout=x["layout"], selector_base=side, **row)


def build(target):
    records = v.load(target/"phase3c/raw/c2/rows.jsonl")
    tables, _ = results.build(target)
    checks = list(mirrors(records))
    axes = list(balance(tables["points"]))
    summary = list(collapse(axes))
    assert len(axes) == 360 and len(summary) == 90 and len(checks) == 544
    outcomes = dict(complements=len(checks), matched=sum(x["match"] for x in checks),
                    checked_terms=len(BASIS), strata=len(axes))
    return dict(contrasts=axes, pooled=summary, complements=checks), outcomes


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    tables, report = build(args.target)
    v.write(args.out or args.target/"phase3c/tables/axes", tables, report)
    print(report)
