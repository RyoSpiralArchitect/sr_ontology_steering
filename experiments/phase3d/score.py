"""D1 and D2. Frozen scoring of each complete response and both directions."""
from collections import Counter, defaultdict
import re

from experiments.phase3d import design as d

TRACKS = ("K", "N", "F")
READS = ("K", "N", "F", "list_kind", "list_name", "part", "sum")
ENDPOINTS = {
    "joint": ("K", "N", "F", "sum"),
    "kind": ("K", "F", "sum"),
    "name": ("N", "F", "sum"),
    "list": ("list_kind", "list_name", "F", "sum"),
    "strict": READS,
}
FLAGS = ("alphabet", "phrase", "swap", "reverse", "frame")


def decode(s, reply):
    if not reply["stopped"] or any(x != 1 for x in reply["ties"]):
        return None
    t = reply["output"].strip()
    if s["route"] == "A":
        return t if t == "7" else None
    if t[-1:] in (".", "!"):
        t = t[:-1]
    if s["form"] == "letter":
        if t.upper() in ("H", "J"):
            return d.ROLES[int(t.upper() == "J") ^ s["order"]]
        return None
    if s["form"] == "list":
        parts = re.fullmatch(r"([a-zA-Z]+)\s*,\s*([a-zA-Z]+)", t)
        if not parts:
            return None
        name = s["probe"] == "list_name"
        items = [w.upper() if name else w.lower() for w in parts.groups()]
        if any(w not in (tuple(s["alphabet"]) if name else d.ROLES) for w in items):
            return None
        return ",".join(items[::1-2*s["order"]])
    if s["route"] == "N":
        return t.upper() if t.upper() in tuple(s["alphabet"]) else None
    if s["route"] == "P":
        return t.lower() if t.lower() in ("fins", "gears") else None
    m = re.fullmatch(r"(?:(?:a|an|the)\s+)?(fish|clock)", t.lower())
    return m.group(1) if m else None


def expected(s, i):
    route, probe = s["route"], s["probe"]
    if route == "F":
        return d.ROLES[s["selected"].index(s["alphabet"][d.FACTS.index(probe)])]
    if route in ("K", "N"):
        values = d.ROLES if route == "K" else s["selected"]
        return values[i ^ int(probe == "other")]
    if route == "L":
        values = d.ROLES if probe == "list_kind" else s["selected"]
        return values[i]+","+values[1-i]
    if route == "P":
        return ("fins", "gears")[i]
    assert route == "A"
    return "7"


def point(s, r):
    i = r["base"]
    answer = decode(s, r)
    return dict(layout=s["layout"], **{k: s[k] for k in FLAGS}, key=s["key"],
                arm=r["arm"], source=d.ROLES[i], tag=s["selected"][i],
                route=s["route"], method=s["style"]+"."+s["form"], probe=s["probe"],
                order=s["order"], raw=r["output"], stopped=r["stopped"],
                any_tie=max(r["ties"]) > 1, initial_tie=r["tied"] > 1, answer=answer,
                original=expected(s, i), target=expected(s, 1-i),
                correct=answer == expected(s, i), wanted=answer == expected(s, 1-i))


def points(records):
    return [point(r["spec"], x) for r in records for x in r["replies"]]


def reduce_probes(rows):
    by = defaultdict(list)
    for x in rows:
        key = tuple(x[k] for k in ("layout", "arm", "source", "route", "method", "probe"))
        by[key].append(x)
    for (layout, arm, source, route, method, probe), pair in by.items():
        pair.sort(key=lambda x: x["order"])
        assert [x["order"] for x in pair] == ([0] if route == "A" else [0, 1])
        x = pair[0]
        assert all(y["original"] == x["original"] and y["target"] == x["target"] for y in pair)
        observed = {y["answer"] for y in pair}
        verdict = ("invalid" if None in observed else "split" if len(observed) != 1 else
                   "correct" if x["correct"] else "wrong")
        yield dict(layout=layout, **{k: x[k] for k in FLAGS}, arm=arm, source=source, tag=x["tag"],
                   route=route, method=method, probe=probe, first=x["raw"],
                   second=pair[1]["raw"] if len(pair) == 2 else None,
                   original=x["original"], target=x["target"], verdict=verdict,
                   stable=x["answer"] if verdict in ("correct", "wrong") else None,
                   correct=all(y["correct"] for y in pair), wanted=all(y["wanted"] for y in pair))


def calibrate(records):
    entries = points(records)
    pairs = list(reduce_probes(entries))
    table, selected = [], {}
    for route in TRACKS:
        choices = []
        for style in d.STYLES:
            for form in d.NAMES if route == "N" else d.FORMS:
                method = style+"."+form
                rows = [r for r in pairs if r["route"] == route and r["method"] == method]
                assert len(rows) == 64
                correct = Counter(r["layout"] for r in rows if r["correct"])
                wins = [l for l in d.layouts(("MN",)) if correct[l["layout"]] == 4]
                groups = {g: sum(l[k] == g for l in wins) for k, vals in
                          (("phrase", ("called", "labeled")), ("frame", ("native", "shared")))
                          for g in vals}
                a, b = d.FACTS if route == "F" else d.DUAL
                skills = {q: sum(x["correct"] for x in rows if x["probe"] == q) for q in (a, b)}
                breakdown = Counter(r["verdict"] for r in rows if r["probe"] == b)
                row = dict(route=route, method=method, complete=len(wins), **groups,
                           weaker=min(groups.values()), first=skills[a], second=skills[b],
                           total=skills[a]+skills[b], second_wrong=breakdown["wrong"],
                           second_split=breakdown["split"], second_invalid=breakdown["invalid"])
                # Use the bottleneck probe for a symmetric tie break on the fixed map.
                priority = min(skills.values()) if route == "F" else skills[b]
                choices.append(((len(wins), row["weaker"], priority, row["total"]), method))
                table.append(row)
        selected[route] = max(choices, key=lambda x: x[0])[1]
    chosen = [r for r in pairs if r["route"] == "L" or r["method"] == selected[r["route"]]]
    suites = list(units(chosen, calibration=True))
    return dict(points=entries, probes=pairs, ranking=table, selected=suites), selected


def units(probes, calibration=False):
    by = defaultdict(dict)
    for p in probes:
        group = by[p["layout"], p["arm"], p["source"]]
        q = p["route"] if p["route"] in TRACKS else p["probe"]
        x = group.setdefault(q, {})
        assert p["probe"] not in x
        x[p["probe"]] = p
    reads = READS[:-2] if calibration else READS
    for (layout, arm, source), items in by.items():
        assert set(items) == set(reads)
        r = items["K"]["self"]
        row = dict(layout=layout, **{k: r[k] for k in FLAGS}, arm=arm, source=source, tag=r["tag"])
        for read in reads:
            expected_probes = (d.DUAL if read in ("K", "N") else d.FACTS if read == "F" else (read,))
            assert set(items[read]) == set(expected_probes)
            for key, x in items[read].items():
                row[read+"_"+key] = x["stable"]
            for test in ("correct", "wanted"):
                row[read+"_"+test] = all(x[test] for x in items[read].values())
        for test in ("correct", "wanted"):
            for name, keys in ENDPOINTS.items():
                if calibration and name == "strict":
                    continue
                row[name+"_"+test] = all(row[k+"_"+test] for k in keys if k in reads)
        yield row


def paired(sides):
    groups = defaultdict(list)
    for row in sides:
        groups[row["layout"], row["arm"]].append(row)
    for (layout, arm), pair in groups.items():
        assert len(pair) == 2 and {r["source"] for r in pair} == set(d.ROLES)
        row = dict(layout=layout, arm=arm, **{k: pair[0][k] for k in FLAGS})
        for key in pair[0]:
            if key.endswith(("_correct", "_wanted")):
                row[key] = all(r[key] for r in pair)
        yield row


def coverage(pairs):
    layouts = [x for x in pairs if x["arm"] == "base"]
    assert len({r["layout"] for r in layouts}) == len(layouts)
    result = {}
    for endpoint in (*READS, *ENDPOINTS):
        key = endpoint+"_correct"
        if key not in layouts[0]:
            continue
        hits = [x for x in layouts if x[key]]
        sub = {str(y): sum(x[k] == y for x in hits)
               for k in ("alphabet", "phrase", "frame") for y in sorted(set(r[k] for r in layouts))}
        result[endpoint] = dict(n=len(layouts), complete=len(hits), groups=sub)
    return result
