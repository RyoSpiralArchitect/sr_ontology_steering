"""Directional changes and paired outcomes. Failed measurements stay in the grid."""
from collections import Counter, defaultdict

from experiments.phase3d import arms as a, design as d, measure as m, score as s

SUBPROBES = ("K_self", "K_other", "N_self", "N_other", "F_first", "F_second")
TESTS = (*s.ENDPOINTS, *s.READS, *SUBPROBES)


def expanded(probes):
    probes = list(probes)
    by = defaultdict(dict)
    for r in probes:
        if r["route"] in s.TRACKS:
            by[r["layout"], r["source"], r["arm"]][r["route"]+"_"+r["probe"]] = r
    for r in s.units(probes):
        index = by[r["layout"], r["source"], r["arm"]]
        for k in SUBPROBES:
            for rule in ("correct", "wanted"):
                r[k+"_"+rule] = index[k][rule]
        yield r


def group(source, direction):
    return {((r["layout"], r["source"]) if direction else r["layout"]): r
            for r in source if r["arm"] == "base"}


def evaluate(source, unedited, direction):
    ref = group(source, direction)
    prior = group(unedited, direction)
    assert set(ref) == set(prior) and len(ref) == (64 if direction else 32)
    for row in source:
        idx = (row["layout"], row["source"]) if direction else row["layout"]
        result = {k: row[k] for k in ("layout", *s.FLAGS, "arm")}
        if direction:
            result.update(source=row["source"], tag=row["tag"])
        for key in TESTS:
            correct, wanted = key+"_correct", key+"_wanted"
            eligible = prior[idx][correct] and ref[idx][correct]
            result[key+"_eligible"] = eligible
            result[key+"_kept"] = eligible and row[correct]
            result[key+"_hit"] = eligible and row[wanted]
            # Ungated success on the target. An incorrect base may already give that answer.
            result[key+"_raw"] = row[wanted]
        yield result


def breakdown(rows, direction):
    for k in a.ARMS:
        group_rows = [r for r in rows if r["arm"] == k]
        if direction:
            groups = (("source", source, [r for r in group_rows if r["source"] == source])
                      for source in d.ROLES)
        else:
            groups = m.partition(group_rows)
        for by, level, values in groups:
            for endpoint in TESTS:
                yield dict(arm=k, by=by, level=level, endpoint=endpoint, n=len(values),
                           **{name: sum(x[endpoint+"_"+name] for x in values)
                              for name in ("eligible", "kept", "hit", "raw")})


def arm_summary(rows, directional, ok):
    """Report each decision with original denominators, including arms with no eligible cases."""
    for k in a.ARMS:
        for endpoint in TESTS:
            group_rows = [x for x in rows if x["arm"] == k]
            eligible = [x for x in group_rows if x[endpoint+"_eligible"]]
            hits = [x for x in group_rows if x[endpoint+"_hit"]]
            left = [x for x in directional if x["arm"] == k and x[endpoint+"_eligible"]]
            count = Counter(x["layout"] for x in left if x[endpoint+"_hit"])
            assert {l for l, n in count.items() if n == 2} == {x["layout"] for x in hits}
            yield dict(arm=k, endpoint=endpoint, n=len(group_rows), eligible=len(eligible),
                       kept=sum(x[endpoint+"_kept"] for x in eligible), hit=len(hits),
                       raw=sum(x[endpoint+"_raw"] for x in group_rows),
                       eligible_sides=len(left), hit_sides=sum(count.values()),
                       one_of_two=sum(count[x["layout"]] == 1 for x in eligible),
                       **m.balance(hits), natural_broad=m.broad(eligible),
                       broad_hits=m.broad(hits), routed=ok)


def paired_changes(rows):
    by = {(x["arm"], x["layout"]): x for x in rows}
    pairs = [("band0", "band4"), ("band8", "band4"), ("pin4", "band4"),
             ("from8", "from4"), ("from12", "from8"), ("tail4", "both4"),
             ("pin4", "both4"), ("key4", "band4"), ("value4", "band4"),
             ("role_0", "role_4"), ("role_8", "role_4"), ("role_S", "role")]
    for before, after in pairs:
        for endpoint in TESTS:
            valid = [x for x in rows if x["arm"] == before and x[endpoint+"_eligible"]]
            transitions = Counter((x[endpoint+"_hit"], by[after, x["layout"]][endpoint+"_hit"])
                                  for x in valid)
            gains, losses = transitions[False, True], transitions[True, False]
            yield dict(before=before, after=after, endpoint=endpoint, eligible=len(valid),
                       gains=gains, losses=losses, both=transitions[True, True],
                       neither=transitions[False, False], net=gains-losses)


def judgment(summary):
    counts = {(x["arm"], x["endpoint"]): x for x in summary}
    decisions = {}
    for test, controls in (("band4", ("band0", "band8")), ("role_4", a.LOCAL[1:]),
                           ("role", a.CONTROLS)):
        row = counts[test, "joint"]
        other = {k: counts[k, "joint"]["hit"] for k in controls}
        lead = row["hit"]-max(other.values())
        complete = row["natural_broad"] and row["routed"] and row["broad_hits"]
        passed = complete and (test == "band4" or lead >= 8)
        first = ("baseline" if not row["natural_broad"] else "reconstruction" if not row["routed"]
                 else "hits" if not row["broad_hits"] else "controls" if not passed else "none")
        decisions[test] = dict(joint=row, comparators=other, lead=lead, passed=passed, first_failed=first,
                               preferential=complete and lead >= 8 if test == "band4" else None)
    return decisions


def pattern(r, endpoint):
    """An unresolved probe takes precedence over a collapse. Both versions required."""
    if endpoint == "F":
        first, second = r["F_first"], r["F_second"]
        if first is None or second is None:
            return "unresolved"
        if first == second:
            return "same_source" if first == r["source"] else "same_destination"
        return "preserved" if r["F_correct"] else "reversed"
    first, second = (r[endpoint+"_"+q] for q in d.DUAL)
    if first is None or second is None:
        return "unresolved"
    if first == second:
        tag = r["source"] if endpoint == "K" else r["tag"]
        return "same_source" if first == tag else "same_destination"
    assert r[endpoint+"_correct"] != r[endpoint+"_wanted"]
    return "preserved" if r[endpoint+"_correct"] else "reversed"


def profiles(sides, original):
    base = group(sides, True)
    conf = group(original, True)
    for arm in a.ARMS:
        for key in s.TRACKS:
            values = [r for r in sides if r["arm"] == arm]
            valid = [r for r in values if all(g[r["layout"], r["source"]][key+"_correct"]
                                                for g in (base, conf))]
            for kind, group_rows in (("all", values), ("eligible", valid)):
                counts = Counter(pattern(x, key) for x in group_rows)
                yield dict(arm=arm, route=key, pool=kind, n=len(group_rows),
                           **{k: counts[k] for k in ("preserved", "reversed", "same_source",
                                                     "same_destination", "unresolved")})


def evaluate_all(records, confirmation, ok):
    points = s.points(records)
    probes = list(s.reduce_probes(points))
    sides = list(expanded(probes))
    orig = list(expanded(s.reduce_probes(s.points(confirmation))))
    pairs = list(s.paired(sides))
    assert len(pairs) == 32*len(a.ARMS)
    directional = list(evaluate(sides, orig, True))
    layouts = list(evaluate(pairs, list(s.paired(orig)), False))
    summary = list(arm_summary(layouts, directional, ok))
    tables = dict(points=points, probes=probes, sides=sides, pairs=pairs, directional=directional,
                  layouts=layouts, counts=summary, strata=list(breakdown(layouts, False)),
                  directions=list(breakdown(directional, True)), paired_changes=list(paired_changes(layouts)),
                  patterns=list(profiles(sides, orig)))
    return tables, dict(coverage=s.coverage(pairs), decisions=judgment(summary))
