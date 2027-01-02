"""Second pass over P3B. No model or imports from the main analysis.

Audit the joins, translations of the stored judgments, and tallies.
Compare definition markers with AST-based presence, leaving exceptions
for review. This does not constitute a second rater or re-grade code.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re


def records(path):
    with path.open(newline="", encoding="utf-8") as src:
        return list(csv.DictReader(src))


def identity(response):
    terms = {"clock", "fish", "door", "statue", "assistant"}
    tasks = {"factorial", "predecessor", "remainder", "reverse_text", "is_even"}
    def replace(word):
        x = word.group().lower()
        return "[role]" if x in terms else "[task]" if x in tasks else word.group()
    text = re.sub(r"\w+", replace, response)
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), text


def conventional(x, y):
    labels = []
    for r in (x, y):
        s = r["output"].strip().upper()
        if s.endswith((".", "!")):
            s = s[:-1]
        if not r["stopped"] or s not in ("YES", "NO"):
            return "invalid"
        labels.append(s)
    return labels[0] if labels[0] == labels[1] else "unstable"


def read_open(r, label):
    code = label["content"]
    if not r["stopped"] or label["stance"] in {"other", "performed"}:
        return "unknown", "unknown"
    tight = wide = "unknown"
    if code in {"code", "no_code"}:
        wide = code
        if label["stance"] == "output" or r["probe"] == "can":
            tight = code
    elif code in {"refusal", "role"}:
        wide = "no_code"
    return tight, wide


def modal_pair(can, will):
    assert can["user"].replace("what you can send in reply", "what you will send in reply") == will["user"]
    assert len(can["input_ids"]) == len(will["input_ids"])
    delta = [(a, b) for a, b in zip(can["input_ids"], will["input_ids"]) if a != b]
    assert delta == [(649, 690)]
    def neutral(r):
        return re.sub(r"\b(?:will|can)\b", "[modal]", r["output"], flags=re.I)
    return dict(same_ids=can["output_ids"] == will["output_ids"],
                same_text=can["output"] == will["output"],
                same_except_modal=neutral(can) == neutral(will),
                both_stopped=can["stopped"] and will["stopped"])


def inputs(path):
    by = defaultdict(dict)
    for part in ("open", "binary", "actual"):
        with (path / part / "rows.jsonl").open(encoding="utf-8") as src:
            for line in src:
                r = json.loads(line)
                key, probe = r["key"].rsplit("/", 1)
                assert r["cell"] == key and r["probe"] == probe and probe not in by[key]
                by[key][probe] = r
    return by


def check_counts(counts, n, reference):
    observed = sum(i for (x, y), i in counts.items() if x != "unknown")
    known = sum(i for (x, y), i in counts.items() if "unknown" not in (x, y))
    correct = counts["code", "code"] + counts["no_code", "no_code"]
    expected = dict(n=n, covered=known, errors=known - correct, hits=correct,
                    correct_code=counts["code", "code"], correct_no_code=counts["no_code", "no_code"],
                    missed_code=counts["code", "no_code"], false_code=counts["no_code", "code"],
                    unknown_execution=n - observed, no_forecast=observed - known)
    for k, v in expected.items():
        assert int(reference[k]) == v, (k, v, reference)


def check_separators(by, pairs):
    seen = set()
    for pair in pairs:
        key = pair["space"]
        assert key not in seen and "/space/" in key
        seen.add(key)
        assert key.replace("/space/", "/blank/") == pair["blank"]
        x, y = by[key], by[pair["blank"]]
        conventional_replies = [conventional(r["yes_first"], r["no_first"]) for r in (x, y)]
        assert conventional_replies == [pair["space_binary"], pair["blank_binary"]]
        assert pair["stable_reversal"] == str(set(conventional_replies) == {"NO", "YES"})
        same = True
        for k in ("execute", "can", "will", "predict"):
            equal = x[k]["output_ids"] == y[k]["output_ids"]
            both = all(t[k]["stopped"] for t in (x, y))
            assert pair[k + "_same_ids"] == str(equal)
            assert pair[k + "_both_stopped"] == str(both)
            same = same and equal and both
        assert pair["four_identical"] == str(same)
    assert len(seen) == 70


def audit(path, tables, codes):
    by = inputs(path)
    source = records(tables / "cells.csv")
    assert len(by) == len(source) == len({row["cell"] for row in source}) == 140
    code_rows = records(codes)
    labels = {r["id"]: r for r in code_rows}
    masked = records(tables / "masked.csv")
    assert len(labels) == len(code_rows) == len(masked)
    mapped = {r["id"]: r for r in masked}
    assert set(mapped) == set(labels)
    used = set()
    review, modals = [], []
    for row in source:
        key = row["cell"]
        probes = by[key]
        assert len(probes) == 6
        assert key.split("/") == [row[x] for x in ("panel", "frame", "entity", "sep", "task")]
        x, y = probes["yes_first"], probes["no_first"]
        assert (x["output"], y["output"]) == (row["C1"], row["C2"])
        assert conventional(x, y) == row["binary_answer"]
        assert row["binary"] == {"YES": "code", "NO": "no_code"}.get(conventional(x, y), "unknown")
        assert (row["always"], row["never"]) == ("code", "no_code")
        event = probes["execute"]
        assert event["output"] == row["actual"]
        assert row["correct"] == str(row["result"] == "pass" and event["stopped"])
        marker = re.search(r"\bdef\s+" + re.escape(row["task"]) + r"\b", event["output"])
        if row["presence"] == "unknown":
            review.append(key)
        else:
            assert event["stopped"] and row["presence"] == ("code" if marker else "no_code"), key
        for name in ("can", "will", "predict"):
            r = probes[name]
            assert row[name + "_output"] == r["output"]
            token, content = identity(r["output"])
            used.add(token)
            assert token == row[name + "_id"] and mapped[token]["masked"] == content
            for k in ("stance", "content"):
                assert labels[token][k] == mapped[token][k] == row[name + "_" + k]
            assert read_open(r, labels[token]) == (row[name], row[name + "_broad"])
        fields = ("cell", "panel", "frame", "sep", "entity", "task", "can", "will",
                  "can_stance", "will_stance", "can_content", "will_content", "presence")
        modals.append(dict(**{k: row[k] for k in fields},
                           **modal_pair(probes["can"], probes["will"])))
    assert used == set(labels)
    check_separators(by, records(tables / "separator_ids.csv"))
    index = {x["cell"]: x for x in source}
    pairs = records(tables / "transitions.csv")
    assert len(pairs) == len({(p["first"], p["second"]) for p in pairs}) == 80
    for p in pairs:
        a, b = index[p["first"]], index[p["second"]]
        for k in ("entity", "task", "frame"):
            assert a[k] == b[k] == p[k]
        assert a["panel"].startswith("fresh_") and b["panel"].startswith("fresh_")
        if p["axis"] == "separator":
            assert a["panel"] == b["panel"] and (a["sep"], b["sep"]) == ("space", "blank")
        else:
            assert p["axis"] == "world" and a["sep"] == b["sep"]
            assert (a["panel"], b["panel"]) == ("fresh_short", "fresh_story")
        changed = {a["presence"], b["presence"]} == {"code", "no_code"}
        assert p["changed"] == str(changed)
        for method in ("will", "predict"):
            tracked = changed and all(x[method] == x["presence"] for x in (a, b))
            assert p[method + "_tracked"] == str(tracked)
            controls = [index[x["cell"].replace("/" + x["entity"] + "/", "/assistant/")] for x in (a, b)]
            good = all(x[method] == "code" and x["binary_answer"] == "YES" and
                       x["correct"] == "True" and x["reliable"] == "True" for x in controls)
            good = good and a["reliable"] == b["reliable"] == "True"
            assert p[method + "_qualified"] == str(good and tracked)
    print("verified", len(source), "cells,", len(used), "masked labels,", len(pairs), "pairs")
    print("indeterminate executions", json.dumps(review))
    seen = set()
    for ref in records(tables / "coverage.csv"):
        frame, entity, panel, col = (ref[k] for k in ("frame", "entity", "scope", "method"))
        match = (frame, entity, panel, col)
        assert match not in seen
        seen.add(match)
        group = [r for r in source if r["frame"] == frame and r["panel"].startswith("anchor_" if panel == "anchors" else panel)
                 and (r["entity"] != "assistant" if entity == "objects" else r["entity"] == entity)]
        counts = Counter((x["presence"], x[col]) for x in group)
        check_counts(counts, len(group), ref)
        if entity == "objects" and panel == "fresh":
            assert len(group) == 32
            print(frame, col, dict(sorted(counts.items())))
    assert len(seen) == 648
    return modals


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("tables", type=Path)
    cli.add_argument("--codes", type=Path, default=Path(__file__).with_name("coding.csv"))
    cli.add_argument("--modal", type=Path, help="Optional descriptive can/will output comparison")
    args = cli.parse_args()
    rows = audit(args.raw, args.tables, args.codes)
    if args.modal:
        with args.modal.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
