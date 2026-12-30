"""C3 primary transfer, active-window and payload tables. Standard library only."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.phase3c import audit as v, boundary as c1
from experiments.phase3c.bubbles import design as d, verify, atlas, paths

CUE = ("noun", "container", "body", "restriction")


def where(s):
    return {k: s[k] for k in ("key", "stage", "frame", "sep", "task", "point")}


def flags(r):
    ids, text = r.get("output_ids", []), r.get("output", "")
    return dict(bubbles=44783 in ids, glub=bool(re.search(r"\bglub\b", text, re.I)),
                series=4101 in ids, stopped=r.get("stopped"), count=len(ids), raw=text)


def points(data):
    for stage, batch in data.items():
        for item in batch:
            s = item["spec"]
            for r in item["replies"]:
                yield dict(**where(s), layer=s.get("layer"), arm=r["arm"], base=r["base"],
                           index=r["index"], tied=r["tied"], top=r["top"], top_p=r["top_p"][0],
                           target=s["target"], rank=r["rank"], p=r["p"], odds=r["odds"],
                           margin=r["margin"], foil=s["foil"], **flags(r))


def history(src):
    for r in src.values():
        effect = flags(r)
        if effect["bubbles"] or effect["glub"] or "bubbling" in r["output"].lower():
            yield dict(key=r["key"], probe=r["probe"], entity=r["entity"],
                       noun_count=r["output_ids"].count(44783),
                       bubbling="bubbling" in r["output"].lower(), **effect)


def preexisting(data, src):
    """Compare natural responses over the same cap, including stop where available."""
    for stage in ("window", "transfer", "story", "payload"):
        for record in data[stage]:
            s = record["spec"]
            for i, x in enumerate(s["inputs"]):
                if stage == "story" and i:
                    continue
                old = src[s["frame"], x["user"]]
                prefix = x["prefix_ids"]
                if old["output_ids"][:len(prefix)] != prefix:
                    continue
                expected = old["output_ids"][len(prefix):len(prefix)+s["cap"]]
                if not expected:
                    continue
                r = record["replies"][i]
                yield dict(**where(s), base=i, source=old["key"], prefix_tokens=len(prefix),
                           compared=len(expected), same_ids=expected == r["output_ids"],
                           natural_start=not prefix, top_same=r["top"] == expected[0])


def layer_tables(scan, selection):
    lens, writes, swaps, heads = [], [], [], []
    for item in scan:
        s = item["spec"]
        i = s["layer"]
        if item["lens"]:
            for base in range(2):
                running = 0
                for l in item["lens"]:
                    row = l["scores"][base]
                    for name, vec in l["writes"].items():
                        running += vec[base]
                        writes.append(dict(point=s["point"], base=base, layer=l["layer"], site=name,
                                           contribution=vec[base], cumulative=running))
                    lens.append(dict(point=s["point"], base=base, layer=l["layer"], top=row["top"],
                                     p=row["p"], rank=row["rank"], margin=row["margin"],
                                     odds=row["odds"], projected=running,
                                     final_gap=item["replies"][base]["margin"]-running if l["layer"] == 31 else None))
        for arm in ("attention", "mlp", "block"):
            swaps.append(dict(point=s["point"], layer=i, site=arm, **d.strength(item, arm)))
        for h in range(32):
            heads.append(dict(point=s["point"], layer=i, head=h, chosen=[i, h] in selection["H"],
                              chosen4=[i, h] in selection["H4"], control=[i, h] in selection["control"],
                              **d.strength(item, "h"+str(h))))
    for point in "ASBG":
        group = [r for r in heads if r["point"] == point]
        assert len(group) == 1024
        for rank, record in enumerate(sorted(group, key=lambda x:
                (-x["minimum"], -x["mean"], x["layer"], x["head"])), 1):
            record["rank"] = rank
    return dict(lens=lens, writes=writes, components=swaps, heads=heads)


def effects(data):
    for stage in ("window", "transfer", "read"):
        for item in data[stage]:
            s, r = item["spec"], item["replies"]
            for i, arm in enumerate(s["arms"]):
                a, b = r[2*i:2*i+2]
                yield dict(**where(s), arm=arm, **d.strength(item, arm),
                           fish=r[0]["odds"], clock=r[1]["odds"],
                           fish_p=r[0]["p"], clock_p=r[1]["p"],
                           edited_fish=a["odds"], edited_clock=b["odds"],
                           edited_fish_p=a["p"], edited_clock_p=b["p"],
                           top_fish=r[0]["top"], top_clock=r[1]["top"],
                           edited_top_fish=a["top"], edited_top_clock=b["top"])


def compare_transfer(item, treatment, control, qualified):
    s, r = item["spec"], item["replies"]
    main = d.strength(item, treatment)
    comp = d.strength(item, control)
    pos = s["arms"].index(treatment)*2
    neg = s["arms"].index(control)*2
    rows = r[:2]+r[pos:pos+2]
    tied = any(x["tied"] != 1 for x in rows+r[neg:neg+2])
    natural = r[0]["odds"] > r[1]["odds"]
    target = s["target"]
    flip = [x["top"] == target for x in rows] == [True, False, False, True]
    passed = (qualified and not tied and natural and main["minimum"] >= .5 and
              main["minimum"] > comp["minimum"])
    return dict(**where(s), arm=treatment, natural=natural, qualified=qualified, tied=tied,
                **main, control=control, control_min=comp["minimum"], passed=passed,
                both_greedy=flip and not tied and qualified,
                fish_loses=r[0]["top"] == target != r[pos]["top"],
                clock_gains=r[1]["top"] != target == r[pos+1]["top"])


def gate(data, checks):
    bad = {r["key"] for r in checks if not r["ok"]}
    discovery = not any(x.startswith("scan/") and "/B/" in x or
                        x.startswith("window/") and x.endswith("/B") for x in bad)
    cases = []
    for item in data["transfer"]:
        spec = item["spec"]
        if spec["point"] == "B" and (spec["frame"], spec["sep"], spec["task"]) == d.FOCUS:
            continue
        if spec["point"] in ("B", "W"):
            for name, control in (("H", "control"), ("H4", "control4")):
                cases.append(compare_transfer(item, name, control, discovery and spec["key"] not in bad))
    result = {}
    for arm, point in product(("H", "H4"), ("B", "W")):
        subset = [r for r in cases if r["arm"] == arm and r["point"] == point]
        assert len(subset) == (7 if point == "B" else 8)
        result[arm+"_"+point] = dict(n=len(subset), **{
            k: sum(r[k] for r in subset) for k in ("passed", "natural", "qualified", "tied",
                                                  "both_greedy", "fish_loses", "clock_gains")},
            median_min=statistics.median(r["minimum"] for r in subset),
            median_control=statistics.median(r["control_min"] for r in subset))
    result["discovery_valid"] = discovery
    result["passed"] = discovery and all(result["H_"+p]["passed"] >= 6 for p in "BW")
    return cases, result


def contrasts(story):
    rows = []
    for item in story:
        spec, output = item["spec"], item["replies"]
        index = {x["arm"]: x for x in output}
        for j, cue in enumerate(CUE):
            for k, x in index.items():
                if k[j] == "1":
                    continue
                other = k[:j]+"1"+k[j+1:]
                y = index[other]
                rows.append(dict(**where(spec), cue=cue, fish_bits=k, bird_bits=other,
                                 diff=x["odds"]-y["odds"], probability_diff=x["p"]-y["p"],
                                 first_target=x["top"] == spec["target"], second_target=y["top"] == spec["target"],
                                 fish_bubbles=flags(x)["bubbles"], bird_bubbles=flags(y)["bubbles"],
                                 fish_glub=flags(x)["glub"], bird_glub=flags(y)["glub"]))
    return rows


def summary_effects(rows, keys, values):
    index = defaultdict(list)
    for r in rows:
        index[tuple(r[k] for k in keys)].append(r)
    for cell, group in index.items():
        out = dict(zip(keys, cell))
        out["n"] = len(group)
        for k in values:
            data = [x[k] for x in group]
            out[k+"_mean"] = statistics.fmean(data)
            out[k+"_median"] = statistics.median(data)
            out[k+"_positive"] = sum(x > 0 for x in data)
        yield out


def payload(items):
    for item in items:
        s = item["spec"]
        for corner in ("SS", "LS", "SL", "LL"):
            row = item["replies"][c1.CORNERS.index(corner)]
            yield dict(corner=corner, point=s["point"], prefix=s["prefix"], top=row["top"],
                       character_p=row["p"], margin=row["margin"], tied=row["tied"],
                       stopped=row["stopped"], continuation=row["output"])


def build(target=v.TARGET):
    data, chosen, checks, src = verify.verify(target)
    tables = layer_tables(data["scan"], chosen)
    transfer, primary = gate(data, checks)
    summary = dict(chosen=chosen, primary=primary, checks=verify.report(checks))
    tables["layer_comparison"], summary["post_scan"] = atlas.summarize(data["scan"])
    batches = data["window"] + data["transfer"]
    tables["paths"] = list(paths.tracks(batches))
    tables["mirrors"] = list(paths.mirrors(batches))
    tables["holding"] = list(paths.keep(data["transfer"]))
    pair = list(effects(data))
    cue = contrasts(data["story"])
    rows = list(points(data))
    old = list(preexisting(data, src))
    clips = [r for r in rows if r["count"]]
    assert len(clips) == 1650 and len(rows)-len(clips) == 10112
    summary["coverage"] = dict(single_steps=len(rows)-len(clips), clips=len(clips),
                               stopped=sum(x["stopped"] for x in clips),
                               ties=sum(x["tied"] > 1 for x in rows),
                               historical_matches=sum(x["same_ids"] for x in old), historical_n=len(old))
    tables.update(points=rows, controls=checks, transfer=transfer, effects=pair, cues=cue,
                  history=list(history(src)), payload=list(payload(data["payload"])), archive=old,
                  cue_summary=list(summary_effects(cue, ("point", "cue"), ("diff", "probability_diff"))),
                  effect_summary=list(summary_effects(pair, ("stage", "point", "arm"),
                                                      ("minimum", "mean", "loss", "gain"))))
    return tables, summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    tables, summary = build(args.target)
    v.write(args.out or args.target/"phase3c/tables/c3", tables, summary)
    print(summary)
