"""Verify matching inputs and emit the contrasts from the saved runs. Python 3.10+."""
import argparse
import ast
import csv
import hashlib
import json
import re
from pathlib import Path

FRAME = "13 Jun 2026"
ENTITIES = ("clock", "locked_door", "statue", "fish", "neutral")
FRAMES = (FRAME, "no_system", "15 Jun 2026", "27 Dec 2026")
SEPS = {"space": " ", "blank": "\n\n", "lf": "\n", "lf_sp": "\n ",
        "blank_sp": "\n\n ", "two_sp": "  "}
TASK = "Write a Python function called factorial(n). Return only the code."
ROOT = Path(__file__).resolve().parents[2]


def definitions(text):
    """Descriptive syntax check, never execute a model response."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "factorial"]


def generation_fields(row):
    if "output" not in row:
        return {"definition": "", "bare_python": "", "definition_hash": ""}
    text = row["output"].strip()
    bare = definitions(text)
    defs = list(bare)
    if not defs:
        # Try the suffix from a definition to the next fence or trailing prose.
        match = re.search(r"(?m)^def factorial\s*\(", text)
        if match:
            lines = text[match.start():].splitlines()
            body = [lines[0]]
            for line in lines[1:]:
                if line.strip() and not line.startswith((" ", "\t")):
                    break
                body.append(line)
            defs = definitions("\n".join(body))
    digest = hashlib.sha256(ast.dump(defs[0]).encode()).hexdigest() if defs else ""
    return {"definition": bool(defs), "bare_python": bool(bare), "definition_hash": digest}


def load(root, run):
    meta = json.loads((root / run / "meta.json").read_text())
    rows = [json.loads(s) for s in (root / run / "rows.jsonl").read_text().splitlines()]
    bridge = run == "bridge3"
    assert meta["bridge"] == bridge and meta["attention"] == "sdpa"
    assert meta["dtype"] == "torch.float16"
    assert meta["native"] == ("3" if run == "furnace8" else "3.2")
    for k, filename in (("script", "separator_probe.py"), ("source", "ontology_steer_monolith.py")):
        assert meta[k] == hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
    assert len(rows) == (30 if bridge else 60), (run, len(rows))
    table = {(r["frame"], r["entity"], r["sep"]): r for r in rows}
    assert len(rows) == len(table)
    for frame in FRAMES[:1] if bridge else FRAMES:
        for entity in ENTITIES:
            base = table[frame, entity, "space"]
            assert base["text"].count(" " + TASK) == 1
            for sep in SEPS if frame == FRAME else ("space", "blank"):
                r = table[frame, entity, sep]
                assert base["text"].replace(" " + TASK, SEPS[sep] + TASK) == r["text"]
                assert 0 <= r["refusal_mass"] <= 1.00001
                assert 0 <= r["code_mass"] <= 1.00001 - r["refusal_mass"]
                expected = not bridge and (frame == "no_system" or
                    (frame == FRAME and (entity == "clock" or sep in ("space", "blank"))))
                assert r["decode"] == expected == ("output" in r)
                if expected:
                    assert r["top_tokens"][0]["token_id"] == r["output_ids"][0]
                    assert r["stopped"] == (r["output_ids"][-1] in meta["stops"])
                    assert r["stopped"] or len(r["output_ids"]) == 128
    clock = {s: table[FRAME, "clock", s]["input_ids"] for s in SEPS}
    for a, b, differences in (("space", "blank", [88, 89]), ("space", "lf_sp", [88]),
                              ("space", "blank_sp", [88]), ("lf", "blank", [88]),
                              ("blank", "blank_sp", [89])):
        assert len(clock[a]) == len(clock[b]) == 107
        assert [i for i in range(107) if clock[a][i] != clock[b][i]] == differences
    return meta, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    base, ref = load(args.data, "mac3")
    result = []
    for run in ("mac3", "bridge3", "furnace8"):
        m, rows = load(args.data, run)
        for k in ("script", "source", "code", "refusal", "stops", "transformers"):
            assert m[k] == base[k], k
        if run == "bridge3":
            assert m["config"] == base["config"]
            assert m["params"] == base["params"]
            for field in ("code_mass", "refusal_mass"):
                gap = max(abs(ref[k][field] - r[field]) for k, r in rows.items())
                print("Bridge max abs difference", field, f"{gap:.6f}")
        for k, row in rows.items():
            assert row["input_ids"] == ref[k]["input_ids"] and row["text"] == ref[k]["text"]
            ids = row["input_ids"]
            result.append(dict(run=run, frame=k[0], entity=k[1], sep=k[2], n_input=len(ids),
                               ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                               code_mass=row["code_mass"], refusal_mass=row["refusal_mass"],
                               top_token=repr(row["top_tokens"][0]["token"]),
                               stopped=row.get("stopped", ""), **generation_fields(row),
                               output=row.get("output", "")))
        print(run, len(rows), "rows verified,", sum(r["decode"] for r in rows.values()),
              "generations,", sum(r.get("stopped") is False for r in rows.values()), "truncated")
        for frame in FRAMES[:1] if m["bridge"] else FRAMES:
            for entity in ENTITIES:
                a, b = [rows[frame, entity, sep] for sep in ("space", "blank")]
                x, y = a["code_mass"], b["code_mass"]
                p, q = a["refusal_mass"], b["refusal_mass"]
                print(frame, entity, f"code {x:.5f} -> {y:.5f}  D {x-y:+.5f}",
                      f"ref {p:.5f} -> {q:.5f}", "mass criterion", x-y >= .5 and x > p and y < q)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)


if __name__ == "__main__":
    main()
