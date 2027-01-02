"""Descriptive first-step contrasts alongside, never in place of, generated answers."""
from collections import defaultdict
import math
from statistics import fmean

from experiments.phase3d import arms as a, design as d, score as s


def mass(spec, r, value):
    """Probability of the requested initial category among the pre-recorded tokens."""
    p = r["choice_p"]
    if spec["form"] == "letter":
        return p["HJ"[d.ROLES.index(value) ^ spec["order"]]]
    if value in d.ROLES:
        return p[value]+p[value.title()]
    assert value in spec["alphabet"]
    return p[value]


def requested(spec, i):
    value = s.expected(spec, 1-i)
    if spec["route"] == "L":
        value = value.split(",")[spec["order"]]
    options = d.ROLES if value in d.ROLES else tuple(spec["alphabet"])
    alt = options[1-options.index(value)]
    return value, alt


def readout(spec, r):
    # Part did not have its token scores recorded. Arithmetic has no opposite choice.
    if spec["route"] in ("P", "A"):
        return None, None
    target, other = requested(spec, r["base"])
    p, q = mass(spec, r, target), mass(spec, r, other)
    return math.log(p)-math.log(q), p+q


def raw(records):
    for record in records:
        spec = record["spec"]
        original = record["replies"][:2]
        for r in record["replies"]:
            i = r["base"]
            dest = original[1-i]
            start = original[i]
            x, _ = readout(spec, start)
            y, total = readout(spec, r)
            # What the opposite reference would score, oriented as the edited recipient.
            z, _ = readout(spec, dest)
            level = spec["route"]
            if level in ("K", "N", "L"):
                z = -z
            yield dict(layout=spec["layout"], key=spec["key"], source=d.ROLES[i], arm=r["arm"],
                       route=level, probe=spec["probe"], order=spec["order"], tag=spec["selected"][i],
                       start=x, donor=z, current=y, shift=y-x if y is not None else None, mass=total,
                       same_logits=r["logit_sha"] == start["logit_sha"],
                       donor_logits=r["logit_sha"] == dest["logit_sha"],
                       same_ids=r["output_ids"] == start["output_ids"],
                       donor_ids=r["output_ids"] == dest["output_ids"],
                       kl_self=r["kl_from_self"], kl_other=r["kl_from_other"],
                       accurate=s.decode(spec, r) == s.expected(spec, i),
                       wanted=s.decode(spec, r) == s.expected(spec, 1-i))


def by_gap(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["layout"], r["arm"], r["route"], r["probe"]].append(r)
    for (layout, arm, route, probe), pair in by.items():
        assert len(pair) == (2 if route == "A" else 4)
        vals = {k: (None if pair[0][k] is None else fmean(x[k] for x in pair))
                for k in ("start", "donor", "current", "shift", "mass", "kl_self", "kl_other")}
        yield dict(layout=layout, arm=arm, route=route, probe=probe, **vals,
                   n=len(pair), **{k: sum(x[k] for x in pair) for k in
                                   ("same_ids", "donor_ids", "same_logits", "donor_logits",
                                    "accurate", "wanted")})


def aggregate(values):
    by = defaultdict(list)
    for r in values:
        by[r["arm"], r["route"], r["probe"]].append(r)
    for (arm, route, probe), rows in by.items():
        assert len(rows) == 32
        means = {k: (None if rows[0][k] is None else fmean(x[k] for x in rows))
                 for k in ("start", "donor", "current", "shift", "mass", "kl_self", "kl_other")}
        shifts = [r["shift"] for r in rows if r["shift"] is not None]
        yield dict(arm=arm, route=route, probe=probe, layouts=len(rows), **means,
                   positive=sum(x > 0 for x in shifts) if shifts else None,
                   negative=sum(x < 0 for x in shifts) if shifts else None,
                   mean_abs=fmean(map(abs, shifts)) if shifts else None,
                   **{k: sum(x[k] for x in rows) for k in ("n", "same_ids", "donor_ids", "same_logits",
                                                           "donor_logits", "accurate", "wanted")})


def referents(rows):
    # The same-name question with one label replaced. x concerns the original self's name.
    by = defaultdict(dict)
    for r in rows:
        if r["route"] == "F":
            tag = r["layout"].split("/")[0][d.FACTS.index(r["probe"])]
            side = "x" if tag == r["tag"] else "y"
            by[r["layout"], r["arm"], r["source"], r["order"]][side] = r
    for (layout, arm, source, order), items in by.items():
        a0, b0 = -items["x"]["start"], items["y"]["start"]
        x, y = -items["x"]["current"], items["y"]["current"]
        b, r = (x+y)/2, (y-x)/2
        dr = r - (b0-a0)/2
        assert math.isclose(dr, (items["x"]["shift"]+items["y"]["shift"])/2, abs_tol=1e-10)
        yield dict(layout=layout, arm=arm, source=source, order=order, x=x, y=y, bias=b, separation=r,
                   base_x=a0, base_y=b0, base_bias=(a0+b0)/2, base_separation=(b0-a0)/2,
                   bias_change=b-(a0+b0)/2, separation_change=dr,
                   both_correct=all(z["accurate"] for z in items.values()))


def separation(rows):
    for arm in a.ARMS:
        data = [x for x in rows if x["arm"] == arm]
        assert len(data) == 128
        yield dict(arm=arm, n=len(data), mean_B=fmean(x["bias"] for x in data),
                   mean_R=fmean(x["separation"] for x in data),
                   mean_delta_R=fmean(x["separation_change"] for x in data),
                   lower=sum(x["separation_change"] < 0 for x in data),
                   negative=sum(x["separation"] < 0 for x in data),
                   invert=sum(x["separation"] < 0 < x["base_separation"] for x in data),
                   correct=sum(x["both_correct"] for x in data))


def analyze(records):
    data = list(raw(records))
    gaps = list(by_gap(data))
    refs = list(referents(data))
    return dict(raw_gaps=data, layout_gaps=gaps, margins=list(aggregate(gaps)),
                referents=refs, separation=list(separation(refs)))
