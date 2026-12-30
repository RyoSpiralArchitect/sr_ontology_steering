"""Descriptive checks added after viewing the discovery windows.

Never score a reply with a supplied prefix as a spontaneous choice.
The unchanged intervention needed for a replay excludes last-head
patches, which would otherwise move with the end of the given prefix.
"""
from itertools import product

from experiments.phase3c.bubbles import design as d


def follow(ids, stem, continuation):
    assert stem and continuation
    reached = ids[:len(stem)] == stem
    rest = ids[len(stem):] if reached else []
    overlap = min(len(rest), len(continuation))
    return dict(reached=reached, next_id=rest[0] if rest else None,
                compared=overlap, same_first=rest[0] == continuation[0] if rest else None,
                same_overlap=rest[:overlap] == continuation[:overlap] if overlap else None,
                whole_clip=len(rest) >= len(continuation) if reached else None)


def get(item, arm, base):
    r = item["replies"][2*item["spec"]["arms"].index(arm)+base]
    assert (r["arm"], r["base"]) == (arm, base)
    return r


def common_prefix(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))


def tracks(batch):
    """Match the free trajectory from N with independent A, S and B continuations."""
    index = {x["spec"]["key"]: x for x in batch}
    for record in batch:
        s = record["spec"]
        if s["point"] != "N":
            continue
        arms = d.WINDOW if s["stage"] == "window" else ["base", "self", "all", "D", "omit"]
        for arm, base in product(arms, range(2)):
            free = get(record, arm, base)
            ids = free["output_ids"]
            orig = get(record, "base", base)["output_ids"]
            row = dict(key=s["key"], stage=s["stage"], base=base, arm=arm,
                       common=common_prefix(orig, ids), same_free=orig == ids,
                       free_bubble=44783 in ids, free_index=ids.index(44783) if 44783 in ids else None,
                       free_stop=free["stopped"], free=free["output"])
            previous = []
            for point in "ASB":
                other = index[s["key"][:-1]+point]
                prompt = other["spec"]["inputs"][base]
                stem = prompt["prefix_ids"]
                assert prompt["prompt_ids"] == s["inputs"][base]["prompt_ids"]
                assert len(stem) > len(previous) and stem[:len(previous)] == previous
                previous = stem
                reply = get(other, arm, base)
                flags = follow(ids, stem, reply["output_ids"])
                flags.update(top=reply["top"], tied=reply["tied"], p=reply["p"],
                             rank=reply["rank"], target=other["spec"]["target"],
                             bubbles=44783 in reply["output_ids"], clip=reply["output"])
                row.update({point+"_"+k: v for k, v in flags.items()})
            yield row


def mirrors(batch):
    """The opposite receiver plus the complementary window gives the same clamp."""
    for item in batch:
        s = item["spec"]
        assert s["stage"] in ("window", "transfer")
        cases = ([("only"+str(i), "omit"+str(i)) for i in range(8)]
                 if s["stage"] == "window" else [("D", "omit")])
        for (one, other), base in product(cases, range(2)):
            x, y = get(item, one, base), get(item, other, 1-base)
            yield dict(key=s["key"], stage=s["stage"], base=base, arm=one, reciprocal=other,
                       same_digest=x["logit_sha"] == y["logit_sha"],
                       same_ids=x["output_ids"] == y["output_ids"], same_text=x["output"] == y["output"])


def keep(batch):
    """Holding selected outputs vs holding their controls, with the same D intervention.

    Compare log odds in each direction without division by a noisy or near-zero D effect.
    """
    for item in batch:
        s = item["spec"]
        assert s["stage"] == "transfer"
        for (group, control), base in product([("H", "control"), ("H4", "control4")], range(2)):
            raw, donor, chosen, matched = [get(item, arm, base) for arm in
                                          ("base", "D", "D_keep_"+group, "D_keep_"+control)]
            sign = 1 if base == 0 else -1
            keep_delta = sign*(chosen["odds"]-donor["odds"])
            ctrl_delta = sign*(matched["odds"]-donor["odds"])
            yield dict(key=s["key"], point=s["point"], group=group, base=base,
                       target=s["target"], original=raw["odds"], edited=donor["odds"],
                       kept=chosen["odds"], matched=matched["odds"],
                       d_effect=sign*(raw["odds"]-donor["odds"]),
                       hold_change=keep_delta, control_change=ctrl_delta,
                       contrast=keep_delta-ctrl_delta, original_top=raw["top"], d_top=donor["top"],
                       kept_top=chosen["top"], control_top=matched["top"],
                       tied=any(x["tied"] != 1 for x in (raw, donor, chosen, matched)))
