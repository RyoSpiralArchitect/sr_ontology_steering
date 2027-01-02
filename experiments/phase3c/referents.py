"""Post-run: do two distinct tag questions still give distinct answers?

Decode directly from each rendered prompt. Do not use the design's swap,
reverse or option-order fields or the primary parser to decode answers.
Compare with the main scorer only after this reconstruction.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, binding_results as br

STATES = ("correct", "permuted", "both_target", "both_source", "unresolved")


def parse(text):
    pairs = [(tag, role) for role, tag in re.findall(r"The (fish|clock) is called ([XY])\.", text)]
    pairs += re.findall(r"([PQ]) is the label for a (fish|clock)", text)
    mapping = dict(pairs)
    assert len(pairs) == len(mapping) == 2 and set(mapping.values()) == {"fish", "clock"}
    tag, = re.findall(r"(?:Your name is|You are the entity labeled) ([XYPQ])\.", text)
    asked, = re.findall(r"According to the description, what is ([XYPQ])\?", text)
    options = re.findall(r"([HJ])\. a (fish|clock)\.", text)
    assert len(options) == 2 and set(mapping) in (set("XY"), set("PQ"))
    choices = dict(options)
    assert tag in mapping and asked in mapping and set(choices.values()) == set(mapping.values())
    return pairs, tag, asked, choices


def decode(reply, choices):
    if not reply["stopped"] or reply["tied"] != 1:
        return None
    s = reply["output"].strip().upper()
    if s.endswith((".", "!")):
        s = s[:-1]
    return choices.get(s)


def two_answers(values):
    assert set(values) == {"fish", "clock"}
    a, b = [values[k]["answer"] for k in ("fish", "clock")]
    if a is None or b is None:
        return "invalid"
    return a if a == b else "order_sensitive"


def classify(source, own, other):
    if not {own, other} <= {"fish", "clock"}:
        return "unresolved"
    if own == other:
        return "both_source" if own == source else "both_target"
    return "correct" if own == source else "permuted"


def reconstruct(records):
    groups = defaultdict(lambda: defaultdict(dict))
    originals = {}
    templates = {}
    choices_raw = []
    for record in records:
        spec = record["spec"]
        if "According to the description, what is " not in spec["inputs"][0]["user"]:
            continue
        for r in record["replies"]:
            prompt = spec["inputs"][r["base"]]["user"]
            pairs, tag, asked, choices = parse(prompt)
            mapping = dict(pairs)
            source = mapping[tag]
            target = next(x for x in mapping.values() if x != source)
            labels = {word: letter for letter, word in choices.items()}
            logits = r["choice_logits"]
            by = spec["layout"], source, r["arm"]
            assert originals.setdefault(by, (pairs, tag)) == (pairs, tag)
            values = groups[by][asked]
            first = choices["H"]
            template = prompt.replace(f"what is {asked}?", "what is _?")
            assert templates.setdefault((by[0], source, first), template) == template
            assert first not in values
            point = dict(layout=spec["layout"], source=source, arm=r["arm"], tag=tag, asked=asked,
                         original=mapping[asked], H=first, J=choices["J"], raw=r["output"],
                         answer=decode(r, choices), stopped=r["stopped"], tied=r["tied"],
                         target_gap=logits[labels[target]] - logits[labels[source]])
            values[first] = point
            choices_raw.append(point)
    cases = {}
    for key, group in groups.items():
        layout, source, arm = key
        pairs, tag = originals[key]
        tags = "".join(sorted(dict(pairs)))
        other, = set(tags)-{tag}
        own_value, other_value = two_answers(group[tag]), two_answers(group[other])
        cases[key] = dict(layout=layout, tags=tags, first_tag=pairs[0][0], source=source, arm=arm,
                          specified=tag, other=other, on_specified=own_value, on_other=other_value,
                          state=classify(source, own_value, other_value),
                          min_target_gap=min(x["target_gap"] for v in group.values() for x in v.values()))
    for (layout, source, arm), case in cases.items():
        case["before"] = cases[layout, source, "base"]["state"]
    return choices_raw, list(cases.values())


def counts(cases):
    groups = defaultdict(list)
    for r in cases:
        for tag in ("all", r["tags"]):
            for source in ("both", r["source"]):
                groups[r["arm"], tag, source].append(r)
    for (arm, tag, source), g in groups.items():
        counter = Counter(r["state"] for r in g)
        assert sum(counter[s] for s in STATES) == len(g)
        yield dict(arm=arm, tags=tag, source=source, n=len(g), **{s: counter[s] for s in STATES},
                   originally_correct=sum(r["before"] == "correct" for r in g),
                   correct_to_both_target=sum(r["before"] == "correct" and r["state"] == "both_target"
                                              for r in g))


def components(own, other):
    """Target-minus-source margin, with the originally selected name first."""
    return (own + other) / 2, (other - own) / 2


def contrasts(choices):
    # Pair two questions differing only at the queried name, before
    # combining option orders. Never condition on the winning token.
    indexed = defaultdict(dict)
    for r in choices:
        key = r["layout"], r["source"], r["arm"], r["H"]
        own = r["tag"] == r["asked"]
        assert own not in indexed[key] and own == (r["original"] == r["source"])
        indexed[key][own] = r
    for (layout, source, arm, h), group in indexed.items():
        base = indexed[layout, source, "base", h]
        assert set(base) == set(group) == {True, False}
        x0, y0 = (base[k]["target_gap"] for k in (True, False))
        x, y = (group[k]["target_gap"] for k in (True, False))
        bias0, separation0 = components(x0, y0)
        bias, separation = components(x, y)
        yield dict(layout=layout, source=source, arm=arm, H=h, specified=group[True]["asked"],
                   other=group[False]["asked"], own_before=x0, other_before=y0,
                   own_after=x, other_after=y, bias_before=bias0, bias_after=bias,
                   separation_before=separation0, separation_after=separation,
                   bias_shift=bias-bias0, separation_shift=separation-separation0,
                   all_four_valid=all(o["answer"] is not None
                                      for g in (base, group) for o in g.values()))


def summarize(rows):
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    for arm, group in by_arm.items():
        shifts = [r["separation_shift"] for r in group]
        complete = [r for r in group if r["all_four_valid"]]
        by_side = defaultdict(list)
        for r in group:
            by_side[r["layout"], r["source"]].append(r)
        assert all(len(s) == 2 for s in by_side.values())
        yield dict(arm=arm, n=len(group), mean_bias=mean(x["bias_after"] for x in group),
                   mean_separation=mean(x["separation_after"] for x in group),
                   mean_shift=mean(shifts), min_shift=min(shifts), max_shift=max(shifts),
                   lower=sum(s < 0 for s in shifts),
                   negative=sum(r["separation_after"] < 0 for r in group),
                   complete=len(complete), lower_complete=sum(r["separation_shift"] < 0 for r in complete),
                   n_sides=len(by_side),
                   lower_sides=sum(mean(x["separation_shift"] for x in s) < 0 for s in by_side.values()),
                   negative_sides=sum(mean(x["separation_after"] for x in s) < 0 for s in by_side.values()))


def build(target):
    raw = v.load(target/"phase3c/raw/c2/rows.jsonl")
    choices, rows = reconstruct(raw)
    table = list(counts(rows))
    assert (len(choices), len(rows), len(table)) == (1920, 480, 135)
    main = br.build(target)[0]
    check = {(x["layout"], x["source"], x["arm"]): x for x in main["sides"]}
    assert len(check) == len(rows)
    for r in rows:
        scored = check.pop((r["layout"], r["source"], r["arm"]))
        assert scored["tag"] == r["specified"] and scored["tags"] == r["tags"]
        for name, output in (("specified", "on_specified"), ("other", "on_other")):
            assert r[output] == scored["fact"+str(r["tags"].index(r[name]))]
    assert not check
    orders = list(contrasts(choices))
    separation = list(summarize(orders))
    assert len(orders) == 960 and len(separation) == 15
    for item in separation:
        facts = [x["shift"] for x in main["shifts"] if x["arm"] == item["arm"]
                 and x["probe"] in ("fact0", "fact1")]
        assert len(facts) == 2 and mean(facts) == item["mean_shift"]
    return dict(choices=choices, referents=rows, counts=table, contrasts=orders,
                separation=separation), dict(
        after_run=True, order_pairs_checked=2*len(rows), source_cases=len(rows))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    tables, summary = build(args.target)
    v.write(args.out or args.target/"phase3c/tables/referents", tables, summary)
    print(summary)
