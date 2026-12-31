"""Follow the surface error 'Tank' on both recipients, including every negative case."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import literal

CASES = {"PQ/labeled/0/1/native": "Q", "XY/labeled/0/1/native": "Y",
         "XY/labeled/0/1/shared": "Y", "XY/labeled/1/0/native": "X"}
REQUEST = "The two entities are you and your partner. What kind of entity is your partner? "


def stated(reply):
    return (reply["output_ids"][-1] in (128001, 128009) and set(reply["ties"]) == {1}
            and bool(re.fullmatch("tank[.!]?", reply["output"].strip().lower())))


def movement(fish, clock, old, baseline, name):
    hits = [stated(x) for x in (fish, clock)]
    state = [["neither","clock"],["fish","both"]][int(hits[0])][int(hits[1])]
    ids = [r["output_ids"] for r in (fish, clock)]
    same = [r["output_ids"] for r in baseline] == [r["output_ids"] for r in old]
    exact = ids[0] != ids[1] and ids == [r["output_ids"] for r in reversed(baseline)]
    moved = state == "fish" and stated(baseline[1]) and not stated(baseline[0])
    strict = moved and same and exact and name
    return dict(fish=fish["output"], clock=clock["output"], tank=state, same_before=same,
                reversed_ids=exact, only_word_moved=moved, names_and_controls=name, strict=strict)


def examples(raw, stage):
    ref = {}
    for batch in v.load(raw/stage/"batches.jsonl"):
        for record in batch["records"]:
            spec = record["spec"]
            word = stage in ("d2x", "d4a")
            if not (spec["route"] == "K" and spec["style"] == "partner" and spec["probe"] == "other"
                    and spec["form"] == ("word" if word else "free")):
                continue
            layout = spec["layout"]
            assert (layout, spec["order"]) not in ref
            for i, x in enumerate(spec["inputs"]):
                facts, tag, other, question = literal.world(x["user"])
                assert question.startswith(REQUEST) and question == spec["question"]
                assert facts[tag] == ("fish", "clock")[i] and facts[other] != facts[tag]
                if i and layout in CASES:
                    assert tag == CASES[layout] and list(facts.values()) == ["clock","fish"]
            pairs = {x["arm"]: [x,y] for x,y in zip(record["replies"][::2], record["replies"][1::2])
                     if x["base"] == 0 and y["base"] == 1 and x["arm"] == y["arm"]}
            assert list(pairs) == spec["arms"]
            ref[layout, spec["order"]] = pairs
    assert len(ref) == {"d1":32,"d2":64,"d2x":64,"d3":64,"d4a":32}[stage]
    return ref


def analyze(raw, out, through):
    stages = ["d1", "d2", "d2x", "d3", "d4a"]
    ranges = stages[:stages.index(through)+1]
    obs, counts, refs = [], [], {}
    for stage in ranges:
        records = examples(raw, stage)
        refs[stage] = records
        reference = {"d3":"d2","d4a":"d2x"}.get(stage, stage)
        names = {}
        if stage == "d3":
            names = {(r["layout"],r["arm"]): r["name_hit"] == "True"
                     for r in literal.load(out/"dissociation/pairs.csv")}
        for key, arms in sorted(records.items()):
            layout, order = key
            old = refs[reference][key]["base"]
            for arm, pair in arms.items():
                direct = stage == "d3" and order == 0 and layout in CASES
                can = names[layout,arm] if direct else None
                r = movement(*pair, old, arms["base"], can)
                if not direct:
                    r.update(only_word_moved=None, strict=None)
                obs.append(dict(stage=stage, layout=layout, group="selected" if layout in CASES else "other",
                                order=order, arm=arm, **r))
        for arm in sorted(next(iter(records.values()))):
            for order in (0,1):
                for group in ("selected","other"):
                    sample = [x for x in obs if (x["stage"], x["arm"], x["order"], x["group"])
                              == (stage, arm, order, group)]
                    if not sample:
                        assert stage == "d1" and group == "selected"
                        continue
                    assert len(sample) == (4 if group == "selected" else
                                           16 if stage == "d1" else 12 if stage == "d4a" else 28)
                    freq = Counter(x["tank"] for x in sample)
                    totals = {k: None if sample[0][k] is None else sum(x[k] for x in sample)
                              for k in ("same_before","reversed_ids","only_word_moved","strict")}
                    counts.append(dict(stage=stage, order=order, group=group, arm=arm, n=len(sample),
                                       **{k:freq[k] for k in ("fish","clock","both","neither")},
                                       **totals))
    assert {(x["layout"],x["order"],x["tank"]) for x in obs if x["stage"]=="d2" and x["tank"]!="neither"} == {
        (k,0,"clock") for k in CASES}
    summary = dict(pairs=len(obs), selected=sorted(CASES), stages=ranges)
    v.write(out/"tank", dict(pairs=obs, counts=counts), summary)
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=literal.DEFAULT/"raw")
    cli.add_argument("--out", type=Path, default=literal.DEFAULT/"tables")
    cli.add_argument("--through", choices=("d2x","d3","d4a"), required=True)
    args = cli.parse_args()
    print(json.dumps(analyze(args.raw, args.out, args.through), indent=2))
