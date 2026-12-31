"""Distinguish a direct kind answer from what two separate name lookups imply."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import design as d, measure as m, score as s, verify as w


def classify_pair(row):
    """Explain version disagreements and invalids without recoding them as correct."""
    if row["verdict"] in ("wrong", "correct"):
        return row["verdict"]
    if row["verdict"] == "split":
        # For a reversed letter menu the same letter selects opposite kinds.
        if row["method"].endswith(".letter"):
            votes = [row[k].strip().rstrip(".!").upper() for k in ("first", "second")]
            assert votes[0] == votes[1] and votes[0] in ("H", "J")
            return "always_"+votes[0]
        return "split"
    return "invalid"


def errors(probes):
    by = defaultdict(Counter)
    for row in probes:
        if row["route"] in s.TRACKS:
            counts = by[row["arm"], row["route"], row["method"], row["probe"]]
            counts[classify_pair(row)] += 1
    for (arm, route, method, probe), counts in sorted(by.items()):
        yield dict(arm=arm, route=route, method=method, probe=probe, n=sum(counts.values()),
                   **{k: counts[k] for k in ("correct", "wrong", "always_H", "always_J",
                                             "split", "invalid")})


def leaked(points):
    """Literal output of a name in a kind question, including ties and capped replies."""
    for x in points:
        if x["route"] != "K":
            continue
        reply = x["raw"].strip().removesuffix(".").removesuffix("!").upper()
        if reply not in tuple(x["alphabet"]):
            continue
        other, = set(x["alphabet"])-{x["tag"]}
        expected = x["tag"] if x["probe"] == "self" else other
        yield dict(arm=x["arm"], key=x["key"], source=x["source"], method=x["method"],
                   probe=x["probe"], raw=x["raw"], expected_name=expected, follows_name=reply == expected,
                   usable_stop=x["stopped"] and not x["any_tie"])


def compose(sides):
    for x in sides:
        mapping = dict(zip(x["alphabet"], (x["F_first"], x["F_second"])))
        for probe in d.DUAL:
            direct, name = x["K_"+probe], x["N_"+probe]
            kind = x["source"] if probe == "self" else d.ROLES[1-d.ROLES.index(x["source"])]
            # Require both fixed name answers to be correct for an interpretable composition.
            composed = mapping.get(name) if x["F_correct"] else None
            def state(y):
                return ("unresolved" if y is None else "original" if y == kind else "opposite")
            yield dict(layout=x["layout"], arm=x["arm"], source=x["source"], probe=probe,
                       header=x["frame"], phrase=x["phrase"], alphabet=x["alphabet"],
                       tag=x["tag"], direct=direct, name=name, fixed=x["F_correct"],
                       implied=composed, direct_state=state(direct), implied_state=state(composed),
                       agree=None if None in (direct, composed) else direct == composed)


def matrix(rows):
    by = defaultdict(Counter)
    for x in rows:
        counts = by[x["arm"], x["probe"]]
        counts[x["direct_state"]+"_"+x["implied_state"]] += 1
    states = ("original", "opposite", "unresolved")
    for (arm, probe), counts in sorted(by.items()):
        yield dict(arm=arm, probe=probe, n=sum(counts.values()),
                   **{x+"_"+y: counts[x+"_"+y] for x in states for y in states})


def category(sides):
    """Two *separate* direct answers. Keep independent versus list success apart."""
    for x in sides:
        for route in ("K", "N"):
            kind = route == "K"
            self_ref = x["source"] if kind else x["tag"]
            other, = set(d.ROLES if kind else x["alphabet"])-{self_ref}
            seq = x[route+"_self"], x[route+"_other"]
            association = ("unresolved" if None in seq else "original" if seq == (self_ref, other)
                           else "reversed" if seq == (other, self_ref) else
                           "same_self" if seq[0] == self_ref else "same_other")
            listed = x[("list_kind_list_kind" if kind else "list_name_list_name")]
            yield dict(arm=x["arm"], layout=x["layout"], source=x["source"], route=route,
                       self_value=seq[0], other_value=seq[1], pair=association, fixed=x["F_correct"],
                       listed=listed, original_list=listed == self_ref+","+other,
                       exchanged_list=listed == other+","+self_ref)


def analyze(root, out, c2, stage):
    records = w.verify(root/stage, c2, stage, None if stage == "d1" else out/"selection.json")
    if stage == "d1":
        tables, chosen = s.calibrate(records)
        assert v.read(out/"selection.json") == m.select(tables, chosen, w.archive(root/stage))
        points, probes, sides = (tables[k] for k in ("points", "probes", "selected"))
    else:
        points = s.points(records)
        probes = list(s.reduce_probes(points))
        sides = list(s.units(probes))
    pairs = list(compose(sides))
    off = list(leaked(points))
    by = Counter((x["arm"], x["method"], x["probe"]) for x in off)
    rows = dict(errors=list(errors(probes)), composition=pairs, consistency=list(matrix(pairs)),
                independent=list(category(sides)))
    if off:
        rows["names_returned"] = off
        rows["off_menu"] = [dict(arm=k, method=method, probe=q, n=n,
                            follows=sum(x["follows_name"] for x in off
                                        if (x["arm"], x["method"], x["probe"]) == (k, method, q)))
                            for (k, method, q), n in sorted(by.items())]
    summary = dict(archives=w.archive(root/stage), literal_names=len(off),
                   follows_original=sum(x["follows_name"] for x in off),
                   stopped_without_tie=sum(x["usable_stop"] for x in off))
    v.write(out/(stage+"_resolution"), rows, summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=v.TARGET/"phase3d/raw")
    p.add_argument("--c2", type=Path, default=v.TARGET/"phase3c/raw/c2")
    p.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    p.add_argument("stages", nargs="+", choices=list(w.PHASES))
    args = p.parse_args()
    for stage in args.stages:
        print(stage, analyze(args.raw, args.out, args.c2, stage))


if __name__ == "__main__":
    main()
