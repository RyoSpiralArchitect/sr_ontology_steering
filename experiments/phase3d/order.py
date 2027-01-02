"""Relative role order within four matched responses, separate from literal success."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import arms as a, design as d, rule, score as s, verify as w


def item(stage, spec, r):
    assert spec["route"] in ("K", "N")
    kind = spec["route"] == "K"
    fish, clock = spec["selected"]
    p, logit = r["choice_p"], r["choice_logits"]
    f = p["fish"]+p["Fish"] if kind else p[fish]
    c = p["clock"]+p["Clock"] if kind else p[clock]
    gap = math.log(f)-math.log(c)
    upper = logit["Fish"]-logit["Clock"] if kind else logit[fish]-logit[clock]
    expects_fish = (r["base"] == 0) == (spec["probe"] == "self")
    expected = s.expected(spec, r["base"])
    assert expects_fish == (expected == ("fish" if kind else fish))
    return dict(stage=stage, layout=spec["layout"], phrase=spec["phrase"], arm=r["arm"],
                route=spec["route"], order=spec["order"], source=d.ROLES[r["base"]],
                probe=spec["probe"], expects_fish=expects_fish, gap=gap, capital=upper,
                fish_mass=f, mass=f+c, expected=expected, raw=r["output"],
                correct=s.decode(spec, r) == expected)


def collect(stage, records):
    for record in records:
        spec = record["spec"]
        if stage in ("d1", "d2x"):
            if (spec["route"], spec["style"], spec["form"]) != ("K", "partner", "word"):
                continue
        elif spec["route"] not in ("K", "N"):
            continue
        for r in record["replies"]:
            yield item(stage, spec, r)


def group(rows, keys):
    groups = defaultdict(list)
    for x in rows:
        groups[tuple(x[k] for k in keys)].append(x)
    for key, values in sorted(groups.items()):
        yield dict(zip(keys, key)), values


def compare(rows):
    assert len(rows) == 4 and len({(x["source"], x["probe"]) for x in rows}) == 4
    left = [x for x in rows if x["expects_fish"]]
    right = [x for x in rows if not x["expects_fish"]]
    assert len(left) == len(right) == 2
    low_fish, high_fish = min(x["gap"] for x in left), max(x["gap"] for x in left)
    low_clock, high_clock = min(x["gap"] for x in right), max(x["gap"] for x in right)
    return dict(fish_floor=low_fish, clock_ceiling=high_clock, separation=low_fish-high_clock,
                reverse=low_clock-high_fish, ordered=low_fish > high_clock, flipped=low_clock > high_fish,
                mean=fmean(x["gap"] for x in rows),
                contrast=fmean(x["gap"]*(1 if x["expects_fish"] else -1) for x in rows),
                capital_sep=min(x["capital"] for x in left)-max(x["capital"] for x in right),
                prob_sep=min(x["fish_mass"] for x in left)-max(x["fish_mass"] for x in right),
                mass=fmean(x["mass"] for x in rows))


def quartets(rows):
    for key, cases in group(rows, ("stage", "layout", "phrase", "arm", "route", "order")):
        yield dict(**key, **compare(cases))


def menu(rows, quartets):
    for key, values in group(quartets, ("stage", "phrase", "order")):
        group_rows = [x for x in rows if all(x[k] == v for k, v in key.items())]
        assert len(group_rows) == 4*len(values)
        observed = [x["raw"].strip().rstrip(".!").lower() for x in group_rows]
        yield dict(**key, n=len(group_rows), fish=observed.count("fish"), clock=observed.count("clock"),
                   correct=sum(x["correct"] for x in group_rows), layouts=len(values),
                   ordered=sum(x["ordered"] for x in values), minimum=min(x["separation"] for x in values),
                   pooled=min(x["fish_floor"] for x in values)-max(x["clock_ceiling"] for x in values),
                   capital_ordered=sum(x["capital_sep"] > 0 for x in values),
                   mass_ordered=sum(x["prob_sep"] > 0 for x in values),
                   mean=fmean(x["mean"] for x in values), contrast=fmean(x["contrast"] for x in values),
                   mass=fmean(x["mass"] for x in values))


def changes(values, layouts):
    lookup = {(r["layout"], r["arm"]): r for r in layouts}
    by = {}
    for key, rows in group(values, ("stage", "layout", "arm", "route")):
        assert len(rows) == 2 and {x["order"] for x in rows} == {0, 1}
        by[key["stage"], key["layout"], key["arm"], key["route"]] = (
            all(x["ordered"] for x in rows), all(x["flipped"] for x in rows))
    for (layout, arm), test in sorted(lookup.items()):
        fields = {}
        for q in ("K", "N"):
            eligible = by["d2", layout, "base", q][0] and by["d3", layout, "base", q][0]
            kept, flipped = by["d3", layout, arm, q]
            assert not (kept and flipped)
            fields.update({q+"_eligible": eligible, q+"_reverse": eligible and flipped,
                           q+"_kept": eligible and kept, q+"_lost": eligible and not (kept or flipped)})
        fixed = test["F_hit"] and test["sum_hit"]
        yield dict(layout=layout, arm=arm, **fields, facts=fixed,
                   both_eligible=fields["K_eligible"] and fields["N_eligible"],
                   both_reversed=fields["K_reverse"] and fields["N_reverse"],
                   ordered_plus_facts=fields["K_reverse"] and fields["N_reverse"] and fixed,
                   name_plus_facts=fields["N_reverse"] and fixed,
                   joint_generated=test["joint_hit"],
                   overlap=test["joint_hit"] and fields["K_reverse"] and fields["N_reverse"])


def count_changes(rows):
    for key, group_rows in group(rows, ("arm",)):
        assert len(group_rows) == 32
        totals = {k: sum(x[k] for x in group_rows) for k in tuple(group_rows[0])[2:]}
        for q in ("K", "N"):
            assert totals[q+"_eligible"] == sum(totals[q+"_"+k] for k in ("reverse", "kept", "lost"))
        yield dict(**key, n=len(group_rows), **totals)


def analyze(raw, c2, out, edited):
    cal = w.verify(raw/"d1", c2, "d1")
    follow = [r for g in v.load(raw/"d2x/batches.jsonl") for r in g["records"]]
    assert v.read(out/"d2x/summary.json")["archive"] == w.archive(raw/"d2x")
    data = list(collect("d1", cal))+list(collect("d2x", follow))
    pairs = list(quartets(data))
    assert len(pairs) == 96
    tables = dict(menu_replies=data, menu_groups=pairs, menu=list(menu(data, pairs)))
    if edited:
        rows = []
        for stage in ("d2", "d3"):
            assert v.read(out/stage/"summary.json")["archive"] == w.archive(raw/stage)
            rows.extend(collect(stage, w.verify(raw/stage, c2, stage, out/"selection.json")))
        groups = list(quartets(rows))
        assert len(groups) == (1+len(a.ARMS))*32*2*2
        transitions = list(changes(groups, rule.load(out/"d3/layouts.csv")))
        assert len(transitions) == len(a.ARMS)*32
        tables.update(edited_replies=rows, edited_groups=groups, comparison=transitions,
                      counts=list(count_changes(transitions)))
    summary = {k: len(v) for k, v in tables.items()}
    v.write(out/"order", tables, summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=v.TARGET/"phase3d/raw")
    cli.add_argument("--c2", type=Path, default=v.TARGET/"phase3c/raw/c2")
    cli.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    cli.add_argument("--edited", action="store_true")
    args = cli.parse_args()
    print(json.dumps(analyze(args.raw, args.c2, args.out, args.edited), indent=2))
