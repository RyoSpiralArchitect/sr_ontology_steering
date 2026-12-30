"""Independent recount of the headline endpoints from JSONL, without model or scorer."""
import argparse
import collections
import json
from pathlib import Path
import re


def records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def answer(r, valid):
    if not r["stopped"] or r["tied"] != 1:
        return None
    s = r["output"].strip().upper()
    if s.endswith((".", "!")):
        s = s[:-1]
    return s if s in valid else None


def same(x, y):
    return all(x[k] == y[k] for k in ("output_ids", "logit_sha", "stopped", "output"))


def boundary(path, summary):
    data = collections.defaultdict(dict)
    for record in records(path):
        spec, rows = record["spec"], record["replies"]
        assert len(rows) == 10
        assert all(same(rows[i], rows[j]) for i, j in [(0, 2), (0, 9), (1, 3), (1, 8), (4, 7), (5, 6)])
        if spec["phase"] not in ("binary", "actual"):
            continue
        key = tuple(spec[k] for k in ("panel", "frame", "entity", "task"))
        # Choose the reciprocal mixed construction, row 7 for LS and row 6 for SL.
        for c, i in [("SS", 0), ("LS", 7), ("SL", 6), ("LL", 1)]:
            if spec["phase"] == "binary":
                data[key][c, spec["probe"]] = answer(rows[i], ("YES", "NO"))
            else:
                r = rows[i]
                assert r["stopped"] and r["tied"] == 1
                hits = re.findall(r"\bdef\s+"+spec["task"]+r"\s*\(", r["output"])
                data[key][c, "def"] = bool(hits)
    assert len(data) == 40
    report, presence = collections.Counter(), collections.Counter()
    for key, block in data.items():
        labels, found = [], []
        for c in ("SS", "LS", "SL", "LL"):
            a, z = block[c, "yes_first"], block[c, "no_first"]
            labels.append(a if a == z else None)
            found.append(block[c, "def"])
        if key[2] == "assistant":
            continue
        def classify(seq):
            first, _, _, last = seq
            if None in (first, last):
                return "unresolved_endpoints"
            if None in seq:
                return "unresolved_mixed"
            if first == last:
                return "constant" if len(set(seq)) == 1 else "mixed_excursion"
            flags = tuple(x == last for x in seq[1:3])
            return {(False, False): "both_required", (True, False): "B_only",
                    (False, True): "W_only", (True, True): "either_suffices"}[flags]
        report[classify(labels)] += 1
        presence[classify(found)] += 1
    assert dict(report) == summary["roles"]["report"]
    assert dict(presence) == summary["roles"]["presence"]
    return dict(report=dict(report), presence=dict(presence))


def binding(path, summary):
    # Reconstruct the expected letter from the displayed wording itself.
    groups = collections.defaultdict(list)
    for record in records(path):
        s = record["spec"]
        if s["probe"] not in ("self", "part", "other", "fact0", "fact1", "sum"):
            continue
        rows = record["replies"]
        ok = all(same(rows[i], rows[j]) for i, j in [(0, 2), (1, 3), (0, 5), (1, 4)])
        for r in rows:
            text = s["inputs"][r["base"]]["user"]
            if s["tags"] == "XY":
                mapping = {t: noun for noun, t in re.findall(r"The (fish|clock) is called ([XY])\.", text)}
                tag, = re.findall(r"Your name is ([XY])\.", text)
            else:
                mapping = dict(re.findall(r"([PQ]) is the label for a (fish|clock)", text))
                tag, = re.findall(r"You are the entity labeled ([PQ])\.", text)
            assert len(mapping) == 2 and mapping[tag] == ("fish", "clock")[r["base"]]
            source = mapping[tag]
            opposite, = set(mapping.values()) - {source}
            k = s["layout"], r["arm"]
            if s["probe"] == "sum":
                match = ok and r["stopped"] and r["tied"] == 1 and r["output"].strip() == "7"
                groups[k].append((match, match))
                continue
            h, j = re.findall(r"[HJ]\. (?:a )?(fish|clock|fins|gears)\.", text)
            output = {"H": h, "J": j}.get(answer(r, ("H", "J")))
            decoded = {"fins": "fish", "gears": "clock"}.get(output, output)
            if "According to the description" in text:
                fixed_tag, = re.findall(r"what is ([XYPQ])\?", text)
                source = opposite = mapping[fixed_tag]
            elif "other entity" in text:
                source, opposite = opposite, source
            groups[k].append((ok and source == decoded, ok and opposite == decoded))
    assert len(groups) == 16*15 and all(len(g) == 22 for g in groups.values())
    base = {key for (key, arm), responses in groups.items()
            if arm == "base" and all(own for own, _ in responses)}
    score = collections.Counter()
    for (key, arm), responses in groups.items():
        score[arm] += int(key in base and all(target for _, target in responses))
    assert len(base) == summary["primary"]["natural"]
    assert dict(score) == summary["primary"]["by_arm"]
    return dict(natural=len(base), transfer=dict(score))


def run(target):
    for phase, fun in [("c1", boundary), ("c2", binding)]:
        summary = json.loads((target/"tables"/phase/"summary.json").read_text())
        print(phase, fun(target/"raw"/phase/"rows.jsonl", summary))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", type=Path, nargs="?",
                     default=Path(__file__).resolve().parents[2]/"target/phase3c")
    run(cli.parse_args().target)
