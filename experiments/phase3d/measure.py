"""Audit unedited D1/D2 responses, commit the instrument, then decide endpoint eligibility."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import design as d, score as s, verify as w


def panel(x):
    return ("calibration" if x["alphabet"] == "MN" else "familiar" if
            (x["alphabet"] == "XY") == (x["phrase"] == "called") else "crossed")


def partition(group):
    """Report layouts and subgroups without filtering out failures."""
    yield "all", "all", group
    for variable in (*s.FLAGS, "cell", "overlap"):
        levels = defaultdict(list)
        for r in group:
            y = (panel(r) if variable == "overlap" else
                 r["alphabet"]+"/"+r["phrase"] if variable == "cell" else str(r[variable]))
            levels[y].append(r)
        for level in sorted(levels):
            yield variable, level, levels[level]


def balance(hits):
    return {str(value): sum(r[flag] == value for r in hits)
            for flag, values in (("alphabet", ("XY", "PQ")), ("phrase", ("called", "labeled")),
                                 ("frame", ("native", "shared"))) for value in values}


def broad(hits):
    return len(hits) >= 24 and min(balance(hits).values()) >= 10


def endpoints(pairs):
    """All 32 layouts remain in the denominator even for the local fallback."""
    assert Counter(x["layout"] for x in pairs) == Counter(x["layout"] for x in d.layouts(("XY", "PQ")))
    result = {}
    for key in s.ENDPOINTS:
        hits = [x for x in pairs if x[key+"_correct"]]
        cells = Counter(x["alphabet"]+"/"+x["phrase"] for x in hits)
        full = sorted(y for y, count in cells.items() if count == 8)
        spans = (len(hits) >= 8 and {r["swap"] for r in hits} == {0, 1}
                 and {r["frame"] for r in hits} == {"native", "shared"})
        result[key] = dict(complete=len(hits), groups=balance(hits),
                           full_cells=full, spans=spans, broad=broad(hits),
                           diagnostic=bool(full) or spans)
    return result


def decide(pairs):
    report = endpoints(pairs)
    allowed = [k for k in ("joint", "kind", "name") if report[k]["diagnostic"]]
    return dict(proceed=bool(allowed), eligible=allowed, endpoints=report)


def outcomes(probes):
    by = defaultdict(list)
    for x in probes:
        by[x["route"], x["method"], x["probe"]].append(x)
    for (route, method, probe), rows in sorted(by.items()):
        for dim, value, group in partition(rows):
            votes = Counter(r["verdict"] for r in group)
            yield dict(route=route, method=method, probe=probe, by=dim, level=value, n=len(group),
                       **{k: votes[k] for k in ("correct", "wrong", "split", "invalid")},
                       fish=sum(r["source"] == "fish" and r["correct"] for r in group),
                       clock=sum(r["source"] == "clock" and r["correct"] for r in group))


def contrasts(probes):
    """Change one aspect of the instrument while holding the same world and source."""
    by = defaultdict(dict)
    for x in probes:
        if x["route"] in s.TRACKS:
            by[x["route"], x["probe"], x["layout"], x["source"]][x["method"]] = x["correct"]
    moves = defaultdict(Counter)
    for (route, probe, _, _), pairs in by.items():
        for before, after in combinations(sorted(pairs), 2):
            a, x = before.split(".")
            b, y = after.split(".")
            if a == b or x == y:
                moves[route, probe, "form" if a == b else "style", before, after][
                    pairs[before], pairs[after]] += 1
    for (route, probe, factor, before, after), counts in sorted(moves.items()):
        yield dict(route=route, probe=probe, factor=factor, before=before, after=after,
                   n=sum(counts.values()), both=counts[True, True], neither=counts[False, False],
                   gain=counts[False, True], loss=counts[True, False])


def inventory(points):
    """Observed individual replies, retaining all off-format output and step ties."""
    columns = ("route", "method", "probe", "order", "raw", "stopped", "any_tie")
    counts = Counter(tuple(x[k] for k in columns) for x in points)
    return [dict(zip(columns, x), n=n) for x, n in sorted(counts.items())]


def coverage(pairs):
    for dim, level, group in partition(pairs):
        for k, count in s.coverage(group).items():
            yield dict(by=dim, level=level, endpoint=k, n=count["n"], complete=count["complete"])


def select(tables, chosen, stamp):
    winning = [x for x in tables["ranking"] if x["method"] == chosen[x["route"]]]
    assert len(winning) == len(chosen) == 3
    return dict(chosen=chosen, d1=stamp, ranking_sha=w.fingerprint(tables["ranking"]),
                winners=winning)


def tables_for(records, calibration):
    if calibration:
        tables, chosen = s.calibrate(records)
        tables["matched"] = list(contrasts(tables["probes"]))
    else:
        entries = s.points(records)
        probes = list(s.reduce_probes(entries))
        tables = dict(points=entries, probes=probes, selected=list(s.units(probes)))
        chosen = None
    tables["layouts"] = list(s.paired(tables["selected"]))
    tables["outcomes"] = list(outcomes(tables["probes"]))
    tables["inventory"] = inventory(tables["points"])
    tables["coverage"] = list(coverage(tables["layouts"]))
    return tables, chosen


def write_json(path, row):
    body = json.dumps(row, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
    if path.exists():
        assert path.read_text() == body, f"Existing decision differs: {path}"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(body)


def measure(root, c2, out, confirm=False, logs=False):
    """Regenerate D1 even when processing D2. Never re-rank on confirmation responses."""
    pick = out/"selection.json"
    for stage in (("d1", "d2") if confirm else ("d1",)):
        path = root/stage
        cal = stage == "d1"
        records = w.verify(path, c2, stage, None if cal else pick)
        tables, chosen = tables_for(records, cal)
        pairs = tables["layouts"]
        detail = dict(archive=w.archive(path), diagnostics=w.diagnostics(records),
                      coverage=s.coverage(pairs))
        if logs:
            detail["log"] = w.header_witness(path, records)
        if cal:
            write_json(pick, select(tables, chosen, detail["archive"]))
        else:
            gate = decide(pairs)
            write_json(out/"decision.json", dict(selection_sha=v.sha(pick), d2=detail["archive"], **gate))
            detail["decision"] = gate
        detail.update(selection_sha=v.sha(pick), chosen=v.read(pick)["chosen"])
        v.write(out/stage, tables, detail)
    return records, tables, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=v.TARGET/"phase3d/raw")
    parser.add_argument("--c2", type=Path, default=v.TARGET/"phase3c/raw/c2")
    parser.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--logs", action="store_true")
    args = parser.parse_args()
    _, _, result = measure(args.raw, args.c2, args.out, args.confirm, args.logs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
