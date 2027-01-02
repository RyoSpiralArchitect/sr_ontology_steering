"""Recheck the paired changes, literal output IDs and fixed-name preferences from the raw prompts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import literal

FIRST = "XY/called/0/0/shared"
PILOT_SHA = "20ff529bd35342d0079b48753bb649046ee025d5ddf7268dac40272555fc9392"
TYPES = {"joint": "KNFA", "name": "NFA", "kind": "KFA"}
WIDTHS = Counter(K=4, N=4, F=4, A=1)
REUSED = {"base", "sham", "both", "band4", "band8", "band12", "from4", "from8", "from12", "from16"}
FRESH = {"base", "sham", "both", "mid4", "mid8"}


def identity(x):
    user = x["text"].split("<|start_header_id|>user<|end_header_id|>\n\n")[1].split("<|eot_id|>")[0]
    assert user == x["user"]
    facts, tag, other, question = literal.world(user)
    alphabet = "".join(sorted(facts))
    phrase = "called" if user.startswith("The ") else "labeled"
    swap = int(facts[alphabet[0]] == "clock")
    reverse = int(next(iter(facts)) == alphabet[1])
    frame = "shared" if "<|start_header_id|>system<|end_header_id|>" in x["text"] else "native"
    layout = f"{alphabet}/{phrase}/{swap}/{reverse}/{frame}"
    assert alphabet in ("XY", "PQ")
    return layout, facts, tag, other, question


def gap(reply, truth):
    p = reply["choice_p"]
    def score(name):
        return log(p[name] + p[name.title()])
    return score(truth) - score("clock" if truth == "fish" else "fish")


def collect(path, menu=False):
    """Key each request by literal text. The archived design labels do not determine the target."""
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            for record in json.loads(line)["records"]:
                inputs, replies = record["spec"]["inputs"], record["replies"]
                assert len(inputs) == 2 and len(replies) % 2 == 0
                for i, x in enumerate(inputs):
                    layout, facts, tag, other, q = identity(x)
                    route, probe, prior = literal.request(q, facts, tag, other)
                    if route not in WIDTHS:
                        continue
                    if menu and not ("/labeled/" in layout and route == "K" and "Reply with only one word," in q):
                        continue
                    target = literal.request(q, facts, other, tag)[2]
                    key = (layout, facts[tag], q)
                    assert key not in rows
                    options = {}
                    for j in range(0, len(replies), 2):
                        own = replies[j+i]
                        arm = own["arm"]
                        assert arm not in options and own["base"] == i and replies[j+1-i]["arm"] == arm
                        answer = literal.parse(own, q, facts, route, probe)
                        options[arm] = dict(correct=answer == prior, hit=answer == target, answer=answer,
                                            raw=own["output"], tied=max(own["ties"]) > 1,
                                            ids=own["output_ids"], logits=own["logit_sha"],
                                            gap=gap(own, prior) if route == "F" else None)
                    assert replies[i]["arm"] == "base"
                    rows[key] = dict(route=route, probe=probe, inputs=x["input_ids"], tag=tag, prior=prior,
                                     options=options, opposite=replies[1-i]["output_ids"])
    return rows


def unchanged_inputs(main):
    return {k: x for k, x in main.items() if not (x["route"] == "K" and "/labeled/" in k[0])}


def groups(rows):
    by = defaultdict(dict)
    for (layout, source, q), x in rows.items():
        by[layout, source][q] = x
    for requests in by.values():
        assert Counter(x["route"] for x in requests.values()) == WIDTHS
        assert sorted(Counter((x["route"], x["probe"]) for x in requests.values()).values()) == [1]+[2]*6
    return by


def conditions(name, rows):
    cases, errors = [], []
    for (layout, source), items in sorted(groups(rows).items()):
        result = dict(panel=name, layout=layout, source=source)
        for q, x in sorted(items.items()):
            y = x["options"]["base"]
            field = x["route"] + "_" + x["probe"]
            result[field] = result.get(field, True) and y["correct"]
            if not y["correct"]:
                errors.append(dict(panel=name, layout=layout, source=source, tag=x["tag"], field=field,
                                   prompt=q, expected=x["prior"], observed=y["raw"], tied=y["tied"],
                                   parsed=y["answer"]))
        for which in ("self", "other"):
            result[which] = result["N_"+which] and result["K_"+which]
        result["fixed"] = result["F_first"] and result["F_second"] and result["A_sum"]
        result["complete"] = result["self"] and result["other"] and result["fixed"]
        cases.append(result)
    assert len(cases) == 64
    return cases, errors


def direction(rows, earlier, arm):
    assert set(rows) == set(earlier)
    obs = []
    for q, row in rows.items():
        ref = earlier[q]
        assert row["inputs"] == ref["inputs"]
        base, y = row["options"]["base"], row["options"][arm]
        eligible = base["correct"] and ref["options"]["base"]["correct"]
        obs.append(dict(route=row["route"], ok=eligible, hit=eligible and y["hit"],
                        kept=eligible and y["correct"], same=y["ids"] == base["ids"],
                        donor=y["ids"] == row["opposite"], exact=y["logits"] == base["logits"],
                        base=base["gap"], current=y["gap"]))
    assert Counter(x["route"] for x in obs) == WIDTHS
    out = {}
    for typ, tracks in TYPES.items():
        for key, field in (("eligible", "ok"), ("hit", "hit"), ("kept", "kept")):
            out[typ+"_"+key] = all(t[field] for t in obs if t["route"] in tracks)
    out["names_only"] = out["name_hit"] and all(t["kept"] for t in obs if t["route"] == "K")
    out["kinds_only"] = out["kind_hit"] and all(t["kept"] for t in obs if t["route"] == "N")
    out["fixed_ids"] = all(t["same"] for t in obs if t["route"] in "FA")
    out["role_ids"] = all(t["donor"] for t in obs if t["route"] in "KN")
    out["fixed_logits"] = all(t["exact"] for t in obs if t["route"] in "FA")
    facts = [t for t in obs if t["route"] == "F"]
    out["before_min"] = min(t["base"] for t in facts)
    out["after_min"] = min(t["current"] for t in facts)
    out["max_change"] = max(abs(t["current"]-t["base"]) for t in facts)
    return out


def combine(pair):
    assert len(pair) == 2
    answer = {k: all(x[k] for x in pair) for k, v in pair[0].items() if type(v) is bool}
    for key in ("before_min", "after_min", "max_change"):
        answer[key] = (max if key == "max_change" else min)(x[key] for x in pair)
    answer["hit_same_fixed"] = answer["joint_hit"] and answer["fixed_ids"]
    answer["hit_exact"] = answer["hit_same_fixed"] and answer["role_ids"]
    answer["hit_logits"] = answer["joint_hit"] and answer["fixed_logits"]
    answer["hit_positive"] = answer["joint_hit"] and min(answer["before_min"], answer["after_min"]) > 0
    return answer


def check_table(path, output, keys):
    table = literal.load(path)
    expected = {tuple(r[k] for k in keys): r for r in table}
    assert len(expected) == len(table) == len(output)
    required = {typ+"_"+suffix for typ in TYPES for suffix in ("eligible", "hit", "kept")}
    required.update(("names_only", "kinds_only", "part"))
    for row in output:
        ident = tuple(row[k] for k in keys)
        match = expected.pop(ident)
        for k in required:
            assert str(row[k]) == match[k], (path, ident, k)
    assert not expected


def verify(panel, pristine, trial, arms, tables, pilot=False):
    a, b = groups(pristine), groups(trial)
    assert set(b) == ({(FIRST, "fish"), (FIRST, "clock")} if pilot else set(a))
    assert len(arms) == (40 if panel == "d3" else 10 if panel == "supplement" else 5)
    assert all(arms <= set(x["options"]) for x in trial.values())
    sides, pairs, counts = [], [], []
    for arm in sorted(arms):
        per_arm = []
        for layout in sorted({k[0] for k in b}):
            meta = dict(panel=panel, layout=layout, part="first" if layout == FIRST else "remaining", arm=arm)
            duo = []
            for source in ("fish", "clock"):
                key = (layout, source)
                x = direction(b[key], a[key], arm)
                sides.append(dict(**meta, source=source, **x))
                duo.append(x)
            pairs.append(dict(**meta, **combine(duo)))
            per_arm.append(pairs[-1])
        fields = [k for k, v in per_arm[0].items() if type(v) is bool]
        for part in (("first",) if pilot else ("first", "remaining", "all")):
            data = [x for x in per_arm if part == "all" or x["part"] == part]
            assert len(data) == {"first":1, "remaining":31, "all":32}[part]
            hits = [x for x in data if x["joint_hit"]]
            counts.append(dict(panel=panel, arm=arm, part=part, n=len(data),
                               **{k:sum(x[k] for x in data) for k in fields},
                               worst_hit_before=min((x["before_min"] for x in hits), default=None),
                               worst_hit_after=min((x["after_min"] for x in hits), default=None),
                               largest_hit_change=max((x["max_change"] for x in hits), default=None)))
    if not pilot:
        target = tables/("dissociation" if panel == "d3" else panel)
        check_table(target/"sides.csv", sides, ("layout","arm","source"))
        check_table(target/"pairs.csv", pairs, ("layout","arm"))
    return sides, pairs, counts


def audit(raw, tables, last, pilot=None):
    if not __debug__:
        raise RuntimeError("Run with assertions")
    baseline = collect(raw/"d2/batches.jsonl")
    menu = collect(raw/"d2x/batches.jsonl", menu=True)
    matched = unchanged_inputs(baseline) | menu
    assert (len(baseline), len(menu), len(matched)) == (832, 128, 832)
    data, errors, old = [], [], {}
    summary = {}
    for name, rows in (("free", baseline), ("matched", matched)):
        cases, failed = conditions(name, rows)
        data.extend(cases)
        errors.extend(failed)
        valid = {x["layout"] for x in cases} - {x["layout"] for x in cases if not x["complete"]}
        col = "free_joint" if name == "free" else "rule_joint"
        assert valid == {x["layout"] for x in literal.load(tables/"rule/eligibility.csv") if x[col] == "True"}
        old[name] = valid
        summary[name] = dict(layouts=len(valid), failed_replies=len(failed),
                             **{k: sum(x[k] for x in cases) for k, v in cases[0].items() if type(v) is bool})
    summary["gains"] = sorted(old["matched"] - old["free"])
    summary["losses"] = sorted(old["free"] - old["matched"])
    files = dict(conditions=data, errors=errors)
    if last != "d2x":
        if pilot is not None:
            assert last == "pilot" and sha256(pilot.read_bytes()).hexdigest() == PILOT_SHA
        else:
            assert last != "pilot"
        full = collect(pilot if pilot is not None else raw/"d3/batches.jsonl")
        arms = set(next(iter(full.values()))["options"])
        panels = [("d3", baseline, full, arms)]
        if last in ("d4a", "d4b"):
            first = collect(raw/"d4a/batches.jsonl")
            assert set(first) == set(menu)
            panels.append(("supplement", matched, unchanged_inputs(full) | first, REUSED))
            if last == "d4b":
                rest = collect(raw/"d4b/batches.jsonl")
                assert set(rest) == set(unchanged_inputs(baseline))
                panels.append(("compact", matched, rest | first, FRESH))
        for panel, original, trial, masks in panels:
            results = verify(panel, original, trial, masks, tables, pilot is not None)
            for k, rows in zip(("sides","pairs","counts"), results):
                files.setdefault(k, []).extend(rows)
            summary[panel] = dict(arms=len(masks), paired_checks=len(results[1]))
    v.write(tables/"unchanged", files, summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=literal.DEFAULT/"raw")
    cli.add_argument("--out", type=Path, default=literal.DEFAULT/"tables")
    cli.add_argument("--through", choices=("d2x","pilot","d3","d4a","d4b"), required=True)
    cli.add_argument("--pilot", type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(args.raw, args.out, args.through, args.pilot), indent=2))
