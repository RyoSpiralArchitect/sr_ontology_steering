"""Pair identification and directed changes by depth without any new estimates."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, pair_readout as old
from experiments.phase3d import arms as a, design as d, margins as g, measure as m, outcomes as o
from experiments.phase3d import score as s, verify as w


def pairs(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["spec"]["layout"]].append(r["audit"]["natural"])
    for x in d.layouts(("XY", "PQ")):
        pair = dict(x, selectors=x["selected"], tags=x["alphabet"])
        assert len(groups[x["layout"]]) == 19
        yield from old.readout(m.panel(x), pair, groups[x["layout"]])


def historical(c2, records):
    assert v.sha(c2/"rows.jsonl") == w.C2["rows.jsonl"]
    prior, current = defaultdict(set), defaultdict(set)
    for r in v.load(c2/"rows.jsonl"):
        prior[r["spec"]["layout"]].add(r["audit"]["natural_sha"])
    for r in records:
        if m.panel(r["spec"]) == "familiar":
            current[r["spec"]["layout"].replace("/called/", "/").replace("/labeled/", "/")].add(
                r["audit"]["natural_sha"])
    assert set(prior) == set(current) and len(prior) == 16
    for layout in sorted(prior):
        yield dict(layout=layout, old_hashes=len(prior[layout]), new_hashes=len(current[layout]),
                   common=len(prior[layout] & current[layout]), identical=prior[layout] == current[layout],
                   one_shared=len(prior[layout] | current[layout]) == 1)


def depth(rows, eligible, predictions):
    correct = {(x["layout"], x["window"]): x["correct"] for x in predictions
               if x["span"] == "selector" and x["projection"] == "both"}
    case = {(x["layout"], x["arm"]): x for x in eligible}
    by = defaultdict(dict)
    for r in rows:
        if r["route"] in ("K", "N"):
            by[r["layout"], r["route"], r["probe"]][r["arm"]] = r["shift"]
    for (layout, route, probe), h in sorted(by.items()):
        assert set(h) == set(a.ARMS)
        assert h["base"] == 0
        level = route+"_"+probe
        overall = {0: h["both"], 28: h["band28"], 32: 0}
        overall.update({b: h["from"+str(b)] for b in a.WINDOWS[1:-1]})
        assert math.isclose(math.fsum(overall[b]-overall[b+4] for b in a.WINDOWS),
                            h["both"], abs_tol=1e-10)
        desc = dict(layout=layout, route=route, probe=probe, full=h["both"])
        for b in a.WINDOWS:
            arm = "band"+str(b)
            r = case[layout, arm]
            yield dict(**desc, start=b, identified=correct[layout, f"{b:02}-{b+3:02}"],
                       isolated=h[arm], conditional=overall[b]-overall[b+4],
                       cumulative=overall[b], eligible=r[level+"_eligible"], hit=r[level+"_hit"],
                       joint_eligible=r["joint_eligible"], joint_hit=r["joint_hit"])


def ratios(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["route"], r["probe"], r["start"]].append(r)
    for (route, probe, b), group in sorted(by.items()):
        assert len(group) == 32
        means = {k: fmean(x[k] for x in group) for k in ("full", "isolated", "conditional", "cumulative")}
        ratios = {k+"_ratio": means[k]/means["full"] if means["full"] > 0 else None
                  for k in ("isolated", "conditional", "cumulative")}
        counts = {k: sum(x[k] for x in group) for k in
                  ("identified", "eligible", "hit", "joint_eligible", "joint_hit")}
        yield dict(route=route, probe=probe, start=b, n=len(group), **means, **ratios, **counts)


def path_changes(rows):
    by = defaultdict(dict)
    for r in rows:
        if r["route"] in ("K", "N"):
            by[r["layout"], r["route"], r["probe"]][r["arm"]] = r["shift"]
    for (layout, route, probe), h in sorted(by.items()):
        yield dict(layout=layout, route=route, probe=probe, band4=h["band4"], pin4=h["pin4"],
                   tail_contrast=h["band4"]-h["pin4"], key4=h["key4"], value4=h["value4"],
                   residual=h["band4"]-h["key4"]-h["value4"],
                   symmetry0=h["band0"]+h["from4"]-h["both"],
                   symmetry4=h["band4"]+h["except4"]-h["both"],
                   symmetry_st=h["selector"]+h["tail"]-h["both"])


def results(raw, c2, out):
    original = w.verify(raw/"d2", c2, "d2", out/"selection.json")
    records = w.verify(raw/"d3", c2, "d3", out/"selection.json")
    assert v.read(raw/"d3/meta.json")["decision_sha"] == v.sha(out/"decision.json")
    def base(data):
        return list(s.paired(o.expanded(s.reduce_probes(s.points(data)))))
    eligible = list(o.evaluate(base(records), base(original), False))
    decisions = list(pairs(records))
    counts = list(old.summarize(decisions))
    assert len(decisions) == 32*81 and len(counts) == 2*81
    gaps = list(g.by_gap(g.raw(records)))
    at_depth = list(depth(gaps, eligible, decisions))
    depth_summary = list(ratios(at_depth))
    paths = list(path_changes(gaps))
    aggregates = []
    for route in ("K", "N"):
        for probe in d.DUAL:
            group = [x for x in paths if x["route"] == route and x["probe"] == probe]
            assert len(group) == 32
            aggregates.append(dict(route=route, probe=probe, n=len(group),
                                   **{k: fmean(x[k] for x in group) for k in tuple(group[0])[3:]}))
    overlap = list(historical(c2, records))
    summary = dict(identical_delta_hashes=sum(x["one_shared"] for x in overlap),
                   cases=len(at_depth), max_symmetry_difference=max(
                       abs(x[k]) for x in paths for k in ("symmetry0", "symmetry4", "symmetry_st")))
    tables = dict(decisions=decisions, counts=counts, depth=at_depth, effects=depth_summary,
                  paths=paths, means=aggregates, overlap=overlap)
    v.write(out/"readout", tables, summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=v.TARGET/"phase3d/raw")
    cli.add_argument("--c2", type=Path, default=v.TARGET/"phase3c/raw/c2")
    cli.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    args = cli.parse_args()
    print(json.dumps(results(args.raw, args.c2, args.out), indent=2))
