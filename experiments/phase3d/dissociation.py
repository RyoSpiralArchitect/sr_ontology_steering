"""What moved on a single recipient? Require two correct baselines before counting a switch."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import design as d, measure as m, outcomes as o, score as s, verify as w
from experiments.phase3d.compact import masks

TESTS = ("joint", "kind", "name")
PILOT = "20ff529bd35342d0079b48753bb649046ee025d5ddf7268dac40272555fc9392"


def units(probes):
    by = defaultdict(dict)
    for x in probes:
        if x["route"] in ("K", "N", "F", "A"):
            key = x["layout"], x["source"], x["arm"]
            group = by[key]
            name = x["route"]+"_"+x["probe"]
            assert name not in group
            group[name] = x
    for (layout, source, arm), group in sorted(by.items()):
        assert len(group) == 7
        ref = group["K_self"]
        row = dict(layout=layout, **{k: ref[k] for k in s.FLAGS}, source=source, tag=ref["tag"], arm=arm)
        for k, item in group.items():
            row[k] = item["stable"]
        for key in ("correct", "wanted"):
            for route in s.TRACKS:
                pair = d.FACTS if route == "F" else d.DUAL
                row[route+"_"+key] = all(group[route+"_"+q][key] for q in pair)
            row["sum_"+key] = group["A_sum"][key]
            for k in TESTS:
                row[k+"_"+key] = all(row[q+"_"+key] for q in s.ENDPOINTS[k])
        yield row


def classify(sides, original):
    base = o.group(sides, True)
    frozen = o.group(original, True)
    assert set(base) == set(frozen) and len(base) == 64
    for x in sides:
        idx = x["layout"], x["source"]
        r = {k: x[k] for k in ("layout", *s.FLAGS, "arm", "source", "tag")}
        r["part"] = "first" if x["layout"] == masks.FIRST else "remaining"
        for k in ("K", "N", "F", "sum", *TESTS):
            eligible = base[idx][k+"_correct"] and frozen[idx][k+"_correct"]
            r[k+"_eligible"] = eligible
            r[k+"_hit"] = eligible and x[k+"_wanted"]
            r[k+"_kept"] = eligible and x[k+"_correct"]
        for k in s.TRACKS:
            r[k+"_pattern"] = o.pattern(x, k)
        r["unchanged_controls"] = r["F_kept"] and r["sum_kept"]
        r["names_only"] = r["name_hit"] and r["K_kept"]
        r["kinds_only"] = r["kind_hit"] and r["N_kept"]
        r["name_without_joint"] = r["joint_eligible"] and r["name_hit"] and not r["joint_hit"]
        yield r


def pair(sides):
    groups = defaultdict(list)
    for x in sides:
        groups[x["layout"], x["arm"]].append(x)
    for rows in groups.values():
        assert sorted(x["source"] for x in rows) == ["clock", "fish"]
        data = {k: rows[0][k] for k in ("layout", *s.FLAGS, "arm", "part")}
        for k, val in rows[0].items():
            if type(val) is bool:
                data[k] = all(x[k] for x in rows)
        yield data


def boundaries(sides):
    by = {(x["layout"], x["source"], x["arm"]): x for x in sides}
    for l, source, arm in sorted(by):
        if arm != "base":
            continue
        for b in (4, 8, 12):
            early, late, joint = (by[l, source, name] for name in
                                  (f"band{b}", f"from{b+4}", f"from{b}"))
            eligible = late["joint_eligible"]
            strict = late["names_only"] and joint["joint_hit"]
            row = dict(layout=l, source=source, part=late["part"], start=b,
                       eligible=eligible, early_kinds_only=early["kinds_only"],
                       late_names_only=late["names_only"], cumulative_joint=joint["joint_hit"],
                       any_name_gap=late["name_without_joint"] and joint["joint_hit"],
                       exact=strict, double=strict and early["kinds_only"])
            for name, point in zip(("window", "later", "combined"), (early, late, joint)):
                for key in ("K_pattern", "N_pattern", "F_pattern", "sum_kept"):
                    row[name+"_"+key] = point[key]
            yield row


def boundary_counts(rows):
    for part in ("first", "remaining"):
        for b in (4, 8, 12):
            values = [x for x in rows if x["start"] == b and x["part"] == part]
            states = [k for k, v in values[0].items() if type(v) is bool and not k.endswith("sum_kept")]
            for source in ("fish", "clock", "sources", "both_directions"):
                sample = [x for x in values if source not in d.ROLES or source == x["source"]]
                if source == "both_directions":
                    paired = defaultdict(list)
                    for x in values:
                        paired[x["layout"]].append(x)
                    assert all(len(group) == 2 for group in paired.values())
                    sample = [{k: all(x[k] for x in group) for k in states} for group in paired.values()]
                yield dict(part=part, start=b, source=source, n=len(sample),
                           **{k: sum(x[k] for x in sample) for k in states})


def tally(rows):
    groups = defaultdict(list)
    for x in rows:
        groups[x["arm"]].append(x)
    for arm, items in sorted(groups.items()):
        for dim, level in (("part", "first"), ("part", "remaining"), ("phrase", "called"),
                           ("phrase", "labeled"), ("all", "all")):
            group = [x for x in items if dim == "all" or x[dim] == level]
            fields = [k for k, value in group[0].items() if type(value) is bool]
            yield dict(arm=arm, by=dim, level=level, n=len(group),
                       **{k: sum(x[k] for x in group) for k in fields})


def shifts(rows, contrasts):
    by = {(x["layout"], x["arm"]): x for x in rows}
    for before, after in contrasts:
        for k in TESTS:
            ok, hit = k+"_eligible", k+"_hit"
            for part in ("first", "remaining", "all"):
                subset = [x for x in rows if x["arm"] == before and x[ok] and by[x["layout"], after][ok]
                          and part in ("all", x["part"])]
                c = Counter((x[hit], by[x["layout"], after][hit]) for x in subset)
                yield dict(before=before, after=after, endpoint=k, part=part, eligible=len(subset),
                           gain=c[False, True], loss=c[True, False], both=c[True, True], neither=c[False, False])


def evaluate(rows, original, with_boundaries=True):
    sides = list(classify(rows, original))
    pairs = list(pair(sides))
    tables = dict(answers=rows, sides=sides, pairs=pairs, counts=list(tally(pairs)),
                  directional=list(tally(sides)))
    if with_boundaries:
        contrasts = [(f"from{b+4}", f"from{b}") for b in (4, 8, 12)]
        steps = list(boundaries(sides))
        tables.update(steps=steps, transitions=list(boundary_counts(steps)))
    else:
        contrasts = [("mid8", "mid4")]
    tables["changes"] = list(shifts(pairs, contrasts))
    return tables


def coverage(tables):
    out = {}
    for arm in sorted({x["arm"] for x in tables["pairs"]}):
        rows = [x for x in tables["pairs"] if x["arm"] == arm]
        assert len(rows) == 32
        for k in TESTS:
            hits = [x for x in rows if x[k+"_hit"]]
            out.setdefault(arm, {})[k] = dict(eligible=sum(x[k+"_eligible"] for x in rows),
                                               hits=len(hits), broad=m.broad(hits), groups=m.balance(hits))
    return out


def raw_units(rows):
    return list(units(s.reduce_probes(s.points(rows))))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=v.TARGET/"phase3d/raw")
    cli.add_argument("--c2", type=Path, default=v.TARGET/"phase3c/raw/c2")
    cli.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    args = cli.parse_args()
    with (args.raw/"d3/batches.jsonl").open("rb") as f:
        prefix = b"".join(next(f) for _ in range(19))
        assert hashlib.sha256(prefix).hexdigest() == PILOT
    d2, d3 = [raw_units(w.verify(args.raw/k, args.c2, k, args.out/"selection.json")) for k in ("d2","d3")]
    tables = evaluate(d3, d2)
    result = coverage(tables)
    assert result["both"]["joint"]["hits"] == sum(x["joint_eligible"] for x in tables["pairs"]
                                                   if x["arm"] == "both") or not v.read(
                                                       args.out/"d3/summary.json")["reconstructed"]
    reference = rule_counts(args.out)
    for arm, row in result.items():
        for k in TESTS:
            assert reference[arm, k] == (row[k]["eligible"], row[k]["hits"])
    v.write(args.out/"dissociation", tables, result)
    print("Reconciled", len(result), "arms with the original endpoints.")


def rule_counts(out):
    from experiments.phase3d import rule
    return {(r["arm"], r["endpoint"]): (int(r["eligible"]), int(r["hit"]))
            for r in rule.load(out/"d3/counts.csv")}


if __name__ == "__main__":
    main()
