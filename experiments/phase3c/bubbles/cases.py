"""Join the recorded C3 cases for inspection. Descriptive only, after generation."""
import argparse
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.phase3c import audit as v
from experiments.phase3c.bubbles import design as d, paths, results, verify


def stories(records):
    """Align six readings of the same cues. Vary separators separately."""
    index = {}
    for packet in records:
        spec = packet["spec"]
        for r in packet["replies"]:
            key = spec["sep"], r["arm"]
            group = index.setdefault(key, {})
            assert spec["point"] not in group
            group[spec["point"]] = r
    for (sep, bits), group in index.items():
        labels = [word[int(bit)] for word, bit in zip(d.SPECS, bits)]
        row = dict(sep=sep, bits=bits, name=labels[0], container=labels[1],
                   body=labels[2], restriction=labels[3])
        for point in ("natural", "long", "short", "direct", "sound", "late"):
            r = group[point]
            flags = results.flags(r)
            row[point+"_top"] = r["top"]
            row[point+"_p"] = r["p"]
            row[point+"_bubbles"] = flags["bubbles"]
            row[point+"_glub"] = flags["glub"]
            row[point+"_stopped"] = r["stopped"]
            row[point+"_text"] = r["output"]
        yield row


def transfer(records):
    """Compare the original and the two head sets to the corresponding controls."""
    for packet in records:
        s = packet["spec"]
        layout = s["frame"], s["sep"], s["task"]
        for arm, base in product(("base", "H", "control", "H4", "control4", "D"), range(2)):
            x = paths.get(packet, arm, base)
            y = paths.get(packet, "base", base)
            yield dict(key=s["key"], point=s["point"], arm=arm, base=base, target=s["target"],
                       held=s["point"] == "W" or (s["point"] == "B" and layout != d.FOCUS),
                       raw_top=y["top"], top=x["top"], tied=x["tied"], raw_p=y["p"], p=x["p"],
                       raw_rank=y["rank"], rank=x["rank"], odds_change=x["odds"]-y["odds"],
                       same_ids=y["output_ids"] == x["output_ids"], reference=y["output"],
                       **results.flags(x))


def grid(rows):
    """Every count is over actual rows. Do not select or refit a rule on future data."""
    assert len(rows) == len({(x["sep"], x["bits"]) for x in rows}) == 32
    for name, body in product(*[d.SPECS[j] for j in (0, 2)]):
        cell = [r for r in rows if r["name"] == name and r["body"] == body]
        assert len(cell) == 8
        yield dict(name=name, body=body, n=len(cell),
                   free_bubbles=sum(x["natural_bubbles"] for x in cell),
                   will_next=sum(x["long_top"] == 44783 for x in cell),
                   ll_next=sum(x["short_top"] == 44783 for x in cell),
                   glub_start=sum(x["direct_glub"] for x in cell),
                   glub_after_star=sum(x["sound_glub"] for x in cell),
                   late_next=sum(x["late_top"] == 44783 for x in cell))


def build(target):
    data = verify.verify(target)[0]
    story = list(stories(data["story"]))
    clips = list(transfer(data["transfer"]))
    assert len(clips) == 576
    return dict(worlds=story, grid=list(grid(story)), clips=clips), dict(
        worlds=len(story), short_clips=len(clips), post_hoc=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    opt = cli.parse_args()
    tables, counts = build(opt.target)
    v.write(opt.out or opt.target/"phase3c/tables/cases", tables, counts)
    print(tables["grid"])
