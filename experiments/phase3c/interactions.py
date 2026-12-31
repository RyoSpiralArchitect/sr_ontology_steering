"""Exploratory C2 factorial contrast, defined after observing all layouts."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, binding as b, binding_results as br

CELLS = ("fish_0", "fish_1", "clock_0", "clock_1")


def contrast(arms, key):
    """All inputs are changes from baseline in the same oriented margin."""
    assert arms["base"][key] == arms["self"][key] == 0
    full = arms["role"][key]
    selector = arms["role_selector"][key]
    tail = arms["role_tail"][key]
    control = max(arms[a][key] for a in br.NUISANCE)
    return dict(full=full, selector=selector, tail=tail,
                interaction=full-selector-tail,
                swap_interaction=arms["both"][key]-arms["selector"][key]-arms["tail"][key],
                best_control=control, above_control=full-control)


def compare(margins):
    by_key = defaultdict(dict)
    for r in margins:
        entry = by_key[r["layout"], r["probe"]]
        assert r["verified"] and r["arm"] not in entry
        entry[r["arm"]] = r
    rows = []
    for (layout, probe), arms in by_key.items():
        assert set(arms) == set(b.ARMS)
        cells = [contrast(arms, k) for k in CELLS]
        pooled = contrast(arms, "shift")
        # The maximum across controls is taken separately at each resolution.
        for key in ("full", "selector", "tail", "interaction", "swap_interaction"):
            assert mean(x[key] for x in cells) == pooled[key]
        assert mean(x["best_control"] for x in cells) >= pooled["best_control"]
        if probe in ("self", "part", "action", "other"):
            # Reciprocal swaps cancel after orienting by recipient and averaging.
            assert pooled["swap_interaction"] == 0
        for key, x in zip((*CELLS, "mean"), [*cells, pooled]):
            rows.append(dict(layout=layout, family=layout.split("/")[0], probe=probe, cell=key, **x))
    return rows


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        unit = "layout" if r["cell"] == "mean" else "source_order"
        for family in ("all", r["family"]):
            groups[family, r["probe"], unit].append(r)
    for (family, probe, unit), g in groups.items():
        it = [r["interaction"] for r in g]
        yield dict(family=family, probe=probe, unit=unit, n=len(g),
                   full=mean(r["full"] for r in g), selector=mean(r["selector"] for r in g),
                   tail=mean(r["tail"] for r in g), mean_interaction=mean(it),
                   min_interaction=min(it), max_interaction=max(it),
                   positive_interaction=sum(x > 0 for x in it),
                   positive_shift=sum(r["full"] > 0 for r in g),
                   beats_controls=sum(r["above_control"] > 0 for r in g),
                   min_lead=min(r["above_control"] for r in g))


def build(target):
    rows = compare(br.build(target)[0]["margins"])
    table = list(summary(rows))
    assert len(rows) == 16*7*5 and len(table) == 3*7*2
    return dict(cells=rows, counts=table), dict(after_run=True, layouts=16, controls=list(br.NUISANCE))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    tables, result = build(args.target)
    v.write(args.out or args.target/"phase3c/tables/interactions", tables, result)
    print(result)
