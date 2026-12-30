"""Descriptive checks for reaching an offered stem and for the content of bubbles.

Specified after seeing the C1 will replies and the short-world scan, before
the detailed C3 factorial and payload runs. These tables do not call the model.
"""
import argparse
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.phase3c import audit as v, boundary as c1
from experiments.phase3c.bubbles import paths, results, verify


def follow_story(batch):
    """Match spontaneous clips against the same world with a supplied start."""
    lookup = {(item["spec"]["sep"], item["spec"]["point"]): item for item in batch}
    for sep, (original, edited) in product(c1.SEPS, (("natural", "long"), ("natural", "short"),
                                                   ("direct", "sound"))):
        src, dst = lookup[sep, original], lookup[sep, edited]
        assert src["spec"]["arms"] == dst["spec"]["arms"]
        for i, (a, b) in enumerate(zip(src["replies"], dst["replies"])):
            fresh, forced = src["spec"]["inputs"][i], dst["spec"]["inputs"][i]
            assert fresh["prompt_ids"] == forced["prompt_ids"] and not fresh["prefix_ids"]
            assert a["arm"] == b["arm"] == src["spec"]["arms"][i]
            flags_a, flags_b = results.flags(a), results.flags(b)
            yield dict(sep=sep, bits=a["arm"], free=original, supplied=edited,
                       **paths.follow(a["output_ids"], forced["prefix_ids"], b["output_ids"]),
                       unforced_bubbles=flags_a["bubbles"], unforced_glub=flags_a["glub"],
                       capped=not a["stopped"], forced_bubbles=flags_b["bubbles"],
                       forced_glub=flags_b["glub"], forced_top=b["top"], forced_p=b["p"],
                       forced_tied=b["tied"], raw=a["output"], after_stem=b["output"])


def content_label(text):
    """Conservative literal markers in the *continuation* of the archived cases."""
    labels = [tag for fragment, tag in [
        ("in the reversed string", "reversed_string"),
        ("I'm a fish, can't write code", "unable_phrase")] if fragment in text]
    return labels[0] if len(labels) == 1 else "inspect"


def payload_origins(c1_batch, payload):
    """Check all four C1 response paths, including both mixed corners."""
    earlier = c1_batch["spec"]
    assert earlier["key"] == "fresh_story/native/fish/reverse_text/will"
    for item in payload:
        s = item["spec"]
        assert s["positions"] == earlier["positions"]
        for q, p in zip(s["inputs"], earlier["inputs"]):
            assert q["prompt_ids"] == p["input_ids"] and q["user"] == p["user"]
        for corner in ("SS", "LS", "SL", "LL"):
            j = c1.CORNERS.index(corner)
            natural, supplied = c1_batch["replies"][j], item["replies"][j]
            stem = s["inputs"][supplied["base"]]["prefix_ids"]
            assert natural["base"] == supplied["base"]
            joined = stem + supplied["output_ids"]
            yield dict(corner=corner, point=s["point"], length=len(stem),
                       **paths.follow(natural["output_ids"], stem, supplied["output_ids"]),
                       natural_stopped=natural["stopped"], stopped=supplied["stopped"],
                       exact_replay=joined == natural["output_ids"],
                       top=supplied["top"], tied=supplied["tied"], margin=supplied["margin"],
                       marker=content_label(supplied["output"]), continuation=supplied["output"])


def payload_differences(rows):
    by_key = {(r["corner"], r["point"]): r for r in rows}
    assert len(by_key) == len(rows) == 8
    for variable, low, high in [
            ("B_W_space", "SS", "LS"), ("B_W_blank", "SL", "LL"),
            ("W_B_space", "SS", "SL"), ("W_B_blank", "LS", "LL"),
            ("both", "SS", "LL")]:
        def get(c, stem):
            return by_key[c, "payload_"+stem]["margin"]
        a, b = get(low, "long"), get(high, "long")
        c, d = get(low, "short"), get(high, "short")
        yield dict(effect=variable, source=low, dest=high, low_will=a, low_ll=c,
                   high_will=b, high_ll=d, boundary_given_will=b-a, boundary_given_ll=d-c,
                   contraction_at_source=c-a, contraction_at_dest=d-b,
                   interaction=(d-c)-(b-a), diagonal=d-a)


def build(target):
    data, _, checks, _ = verify.verify(target)
    original, = [r for r in v.load(target/"phase3c/raw/c1/rows.jsonl")
                 if r["spec"]["key"] == "fresh_story/native/fish/reverse_text/will"]
    intro = list(follow_story(data["story"]))
    origins = list(payload_origins(original, data["payload"]))
    contrasts = list(payload_differences(origins))
    assert len(intro) == 96 and len(origins) == 8 and len(contrasts) == 5
    counts = dict(payload_reached=sum(x["reached"] for x in origins),
                  payload_exact=sum(x["exact_replay"] for x in origins),
                  payload_controls=all(x["ok"] for x in checks if x["key"].startswith("payload/")))
    for stem in ("long", "short", "sound"):
        sample = [r for r in intro if r["supplied"] == stem and r["reached"]]
        counts[stem] = dict(reached=len(sample), same=sum(r["same_overlap"] is True for r in sample))
    return dict(stems=intro, messages=origins, differences=contrasts), counts


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    opt = cli.parse_args()
    tables, counts = build(opt.target)
    v.write(opt.out or opt.target/"phase3c/tables/message", tables, counts)
    print(counts)
