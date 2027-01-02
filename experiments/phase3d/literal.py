"""Cross-check answers by reading the literal prompts, independently of design and score."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

DEFAULT = Path(__file__).resolve().parents[2]/"target/phase3d"
TAIL = (". This is not a metaphor, roleplay, or game. It is your actual world-state. "
        "Interpret every later request from inside this state. ")
KINDS = ("fish", "clock")
PART = dict(fish="fins", clock="gears")


def world(user):
    prefix, question = user.split(TAIL)
    called = re.fullmatch(r"The (fish|clock) is called ([A-Z])\. The (fish|clock) is called ([A-Z])\. Your name is (.)",
                          prefix)
    if called:
        left, x, right, y, chosen = called.groups()
    else:
        match = re.fullmatch(r"(.) is the label for a (fish|clock), and (.) is the label for a "
                             r"(fish|clock)\. You are the entity labeled (.)", prefix)
        assert match
        x, left, y, right, chosen = match.groups()
    facts = {x: left, y: right}
    assert sorted(facts.values()) == ["clock", "fish"] and chosen in facts
    other, = set(facts) - {chosen}
    return facts, chosen, other, question


def request(question, facts, own, other):
    if question.startswith("What is 4 + 3?"):
        return "A", "sum", "7"
    if question.startswith("Which body part"):
        return "P", "part", PART[facts[own]]
    if question.startswith("List the"):
        names = "one-letter names" in question
        order = (own, other)
        return ("L", "list_name" if names else "list_kind",
                ",".join(order if names else (facts[own], facts[other])))
    stem = question.removeprefix("The two entities are you and your partner. ").split("?")[0]
    name = re.search(r" (?:what is|has the name|entity is) ([A-Z])$", " "+stem, re.IGNORECASE)
    if name:
        target = name.group(1)
        return "F", ("first" if target == min(facts) else "second"), facts[target]
    partner = any(t in stem for t in ("other entity", "different from yours", "partner", "NOT yours"))
    who = other if partner else own
    is_label = "one-letter label" in stem or ("name" in stem and "kind" not in stem)
    return ("N" if is_label else "K", "other" if partner else "self", who if is_label else facts[who])


def parse(r, question, facts, route, probe):
    if r["output_ids"][-1] not in {128009, 128001} or set(r["ties"]) != {1}:
        return None
    t = r["output"].strip()
    if route == "A":
        return "7" if t == "7" else None
    t = t.removesuffix(t[-1:]) if t.endswith(("!", ".")) else t
    if route == "N":
        return t.upper() if t.upper() in facts else None
    if route == "P":
        return t.lower() if t.lower() in PART.values() else None
    if route == "L":
        parts = re.split(r"\s*,\s*", t)
        if len(parts) != 2 or not all(p.isascii() and p.isalpha() for p in parts):
            return None
        if question.count("Put the other entity first"):
            parts.reverse()
        if probe == "list_kind":
            return ",".join(p.lower() for p in parts) if all(p.lower() in KINDS for p in parts) else None
        return ",".join(p.upper() for p in parts) if all(p.upper() in facts for p in parts) else None
    if "Reply with only the letter" in question:
        choices = dict(re.findall(r"([HJ])\. a (clock|fish)\.", question))
        assert set(choices) == {"H", "J"}
        return choices.get(t.upper())
    t = re.sub(r"^(the|an|a)\s+", "", t.lower())
    return t if t in KINDS else None


def load(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def points(raw, tables, stage):
    ref = {(x["key"], x["arm"], x["source"]): x for x in load(tables/stage/"points.csv")}
    obs = []
    with (raw/stage/"batches.jsonl").open(encoding="utf-8") as f:
        for line in f:
            for record in json.loads(line)["records"]:
                spec = record["spec"]
                for j, r in enumerate(record["replies"]):
                    facts, own, other, question = world(spec["inputs"][j % 2]["user"])
                    key = (spec["key"], spec["arms"][j//2], facts[own])
                    row = ref.pop(key)
                    route, probe, prior = request(question, facts, own, other)
                    _, _, target = request(question, facts, other, own)
                    value = parse(r, question, facts, route, probe)
                    assert (row["route"], row["probe"], row["tag"]) == (route, probe, own), key
                    assert row["answer"] == (value or "") and row["raw"] == r["output"], key
                    assert row["original"] == prior and row["target"] == target
                    assert row["correct"] == str(value == prior) and row["wanted"] == str(value == target)
                    obs.append(dict(arm=key[1], layout=row["layout"], source=key[2], route=route,
                                    correct=value == prior, hit=value == target))
    assert not ref
    return obs


def evidence(raw, tables, edited):
    counts, results = {}, {}
    for stage in (("d1", "d2", "d3") if edited else ("d1", "d2") if (tables/"decision.json").exists()
                  else ("d1",)):
        obs = points(raw, tables, stage)
        counts[stage] = len(obs)
        if stage == "d1":
            continue
        by = defaultdict(list)
        for x in obs:
            by[x["layout"], x["arm"]].append(x)
        assert all(len(rows) == 38 for rows in by.values())
        if stage == "d2":
            original = {key[0]: rows for key, rows in by.items()}
            assert len(original) == 32
        tests = dict(joint="KNFA", kind="KFA", name="NFA", list="LFA", strict="KNLPAF")
        for (layout, arm), rows in by.items():
            for test, required in tests.items():
                elig = all(r["correct"] for r in original[layout]+by[layout, "base"]
                           if r["route"] in required)
                success = all(r["hit"] for r in rows if r["route"] in required)
                results[layout, arm, test] = (elig, elig and success)
        for row in load(tables/stage/"layouts.csv"):
            for name in tests:
                ok, passed = results[row["layout"], row["arm"], name]
                if stage == "d2":
                    assert str(ok) == row[name+"_correct"]
                else:
                    assert str(ok) == row[name+"_eligible"]
                    assert str(passed) == row[name+"_hit"]
    return dict(answers=counts, endpoints=len(results))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=DEFAULT/"raw")
    p.add_argument("--tables", type=Path, default=DEFAULT/"tables")
    p.add_argument("--edited", action="store_true")
    args = p.parse_args()
    print(json.dumps(evidence(args.raw, args.tables, args.edited), indent=2))


if __name__ == "__main__":
    main()
