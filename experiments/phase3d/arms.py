"""Mask assignments, independent of the model, responses or prompt wording."""
from experiments.phase3c import binding as b

WINDOWS = tuple(range(0, 32, 4))
BANDS = tuple(f"band{i}" for i in WINDOWS)
LATE = tuple(f"from{i}" for i in WINDOWS[1:-1])
CONTROLS = ("anti", "tag", *b.SEEDS)
SIGNED = ("role", *CONTROLS)
LOCAL = tuple(x + "_4" for x in SIGNED)
ARMS = ("base", "sham", "both", "selector", "tail", *BANDS, *LATE, "except4",
        "pin4", "tail4", "both4", "key4", "value4", *SIGNED, *LOCAL,
        "role_0", "role_8", "role_S")
assert len(ARMS) == len(set(ARMS)) == 40
# Left equals right in the same or opposite source row by construction.
CHECKS = (("base", "sham", False), ("base", "both", True),
          ("selector", "tail", True), ("band0", "from4", True),
          ("band4", "except4", True))


def sites(arm, layer, side):
    """Sources of S, then T. Keep means pinned to the recipient. Free means recomputed."""
    assert arm in ARMS and layer in range(32) and side in ("k", "v")
    k, x, f = "keep", "exchange", "free"
    inside = 4 <= layer < 8
    if arm == "base":
        return f, f
    if arm in ("sham", "both", "selector", "tail"):
        return (x if arm in ("both", "selector") else k,
                x if arm in ("both", "tail") else k)
    if arm in BANDS:
        return (x if layer//4 == int(arm[4:])//4 else k), f
    if arm in LATE:
        return (x if layer >= int(arm[4:]) else k), f
    if arm == "except4":
        return (k if inside else x), f
    if arm in ("pin4", "tail4", "both4"):
        return (x if inside and arm != "tail4" else k, x if inside and arm != "pin4" else k)
    if arm in ("key4", "value4"):
        return (x if inside and side == arm[:1] else k), f
    if arm in SIGNED:
        return arm, arm
    name, window = arm.split("_")
    active = window == "S" or layer//4 == int(window)//4
    return (name if active else k), f
