"""A matched-format panel of 416 prompt pairs. D4a and D4b have disjoint inputs."""
from experiments.phase3d import arms as a, design as d

COMMON = ("base", "sham", "both")
SHORT = (*COMMON, "mid8", "mid4")
PREVIOUS = ("band4", "band8", "band12", "from4", "from8", "from12", "from16")
WIDE = (*SHORT, *PREVIOUS)
ARMS = dict(d4a=WIDE, d4b=SHORT)
SIZE = dict(d4a=64, d4b=352)
SCRIPT = ("phase3d_compact.py", "experiments/phase3d/compact/PLAN.md",
          "experiments/phase3d/compact/masks.py", "experiments/phase3d/compact/intervene.py")
FIRST = "XY/called/0/0/shared"


def sites(arm, layer, side):
    if arm in ("mid8", "mid4"):
        start = 8 if arm == "mid8" else 4
        return ("exchange" if start <= layer < 16 else "keep"), "free"
    return a.sites(arm, layer, side)


def keep(s, stage):
    if s["route"] not in ("K", "N", "F", "A"):
        return False
    extra = s["phrase"] == "labeled" and s["route"] == "K"
    return extra == (stage == "d4a")


def schedule(chosen, encode, stage):
    assert chosen == {"K": "partner.free", "N": "legacy.name", "F": "legacy.word"}
    questions = chosen | dict(K="partner.word") if stage == "d4a" else chosen
    tasks = d.schedule(questions, encode, ARMS[stage])
    selected = [s for s in tasks if keep(s, stage)]
    assert len(selected) == SIZE[stage]
    assert len(selected)*2*len(ARMS[stage]) == (1536 if stage == "d4a" else 3520)
    return [[x] for x in selected]


def original(raw2, rawx, stage):
    records = rawx if stage == "d4a" else raw2
    result = {x["spec"]["key"]: x for x in records if keep(x["spec"], stage)
              and (stage == "d4b" or x["spec"]["form"] == "word")}
    assert len(result) == SIZE[stage]
    return result
