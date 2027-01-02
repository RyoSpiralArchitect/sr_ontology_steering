"""Recount the reciprocal swaps from the small public table, without model weights."""
import argparse
import csv
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.phase3d.design import ROLES, layouts

COLUMNS = ("N_self", "K_self", "N_other", "K_other", "F_first", "F_second", "A_sum")
COMMON = ("base", "band4", "band8", "band12", "from12", "from8", "from4", "both")
PANELS = {
    "dissociation": COMMON + ("role_4", "role"),
    "supplement": COMMON,
    "compact": ("base", "mid8", "mid4", "both"),
}
WORLDS = {w["layout"]: w for w in layouts(("XY", "PQ"))}
TABLE = HERE / "role_answers.csv"


def reference(layout, source):
    world = WORLDS[layout]
    tags = world["selected"]
    i = ROLES.index(source)
    facts = tuple(ROLES[tags.index(t)] for t in world["alphabet"])
    return tags[i], source, tags[1-i], ROLES[1-i], *facts, "7"


def keys():
    for panel, arms in PANELS.items():
        yield from product([panel], sorted(WORLDS), ROLES, arms)


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def load(path=TABLE):
    rows = {}
    for item in read(path):
        panel, layout, source, arm = key = tuple(item[k] for k in ("panel", "layout", "source", "arm"))
        if key in rows or layout not in WORLDS or source not in ROLES or arm not in PANELS.get(panel, ()):
            raise ValueError(key)
        values = tuple(item[c] for c in COLUMNS)
        tags = tuple(WORLDS[layout]["alphabet"])
        for value, domain in zip(values, (tags, ROLES, tags, ROLES, ROLES, ROLES, ("7",))):
            if value != "?" and value not in domain:
                raise ValueError((key, value))
        rows[key] = values
    if set(rows) != set(keys()):
        raise ValueError("incomplete panel")
    return rows


def extract(tables):
    """Check that the public subset retains the full analysis eligibility flags."""
    result = {}
    for panel, arms in PANELS.items():
        eligible = {(x["layout"], x["source"]): x["joint_eligible"]
                    for x in read(tables / panel / "sides.csv") if x["arm"] == "base"}
        for row in read(tables / panel / "answers.csv"):
            layout, source, arm = (row[k] for k in ("layout", "source", "arm"))
            if arm not in arms:
                continue
            key = panel, layout, source, arm
            if key in result:
                raise ValueError(key)
            values = tuple(row[c] or "?" for c in COLUMNS)
            if arm == "base" and str(values == reference(layout, source)) != eligible[layout, source]:
                raise ValueError("the earlier baseline is needed to score this panel")
            result[key] = values
    if set(result) != set(keys()):
        raise ValueError("incomplete extraction")
    return result


def hits(rows, panel, arm):
    found = set()
    for layout, src in product(WORLDS, ROLES):
        ref = reference(layout, src)
        if rows[panel, layout, src, "base"] != ref:
            continue
        target = ref if arm == "base" else ref[2:4] + ref[:2] + ref[4:]
        if rows[panel, layout, src, arm] == target:
            found.add((layout, src))
    return found


def both(found):
    return {layout for layout in WORLDS if all((layout, src) in found for src in ROLES)}


def common(rows):
    return hits(rows, "compact", "base") & hits(rows, "supplement", "base")


def split(rows):
    found = set()
    for layout, src in common(rows) & hits(rows, "compact", "mid8"):
        ref = reference(layout, src)
        name, kind, other, partner, *fixed = ref
        if (rows["supplement", layout, src, "band8"] == (name, partner, other, kind, *fixed)
                and rows["supplement", layout, src, "band12"] == (other, kind, name, partner, *fixed)):
            found.add((layout, src))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, help="also check against complete local tables")
    args = parser.parse_args()
    rows = load()
    if args.tables and extract(args.tables) != rows:
        raise ValueError("local tables disagree with the published subset")
    print("panel arm directions/64 reciprocal/32")
    for panel, arms in PANELS.items():
        for arm in arms:
            h = hits(rows, panel, arm)
            print(panel, arm, len(h), len(both(h)))
    eligible = common(rows)
    h = split(rows)
    print("combined split among common eligible directions and pairs",
          f"{len(h)}/{len(eligible)}", f"{len(both(h))}/{len(both(eligible))}", sorted(h))


if __name__ == "__main__":
    main()
