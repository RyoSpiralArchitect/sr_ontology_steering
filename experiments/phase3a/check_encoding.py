"""Verify every prompt and completion using only a local tokenizer, not weights."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

import protocol as p


def check(dataset, model):
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    meta = json.loads((dataset/"meta.json").read_text())
    for name in ("tokenizer.json", "tokenizer_config.json"):
        assert hashlib.sha256((model/name).read_bytes()).hexdigest() == meta["model_hashes"][name]
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    for ids in meta["label_ids"].values():
        assert all(tok.encode(label,add_special_tokens=False) == [idx] for label,idx in ids.items())
    sources = meta["script_hashes"]
    checks = "phase3a_checks.py" in sources
    main = not any(name in sources for name in
                   ("phase3a_checks.py","phase3a_noun_probe.py","phase3a_silent_probe.py"))
    files = ("rows.jsonl",) if checks else ("rows.jsonl","scalar.jsonl")
    for filename in files:
        rows = [json.loads(line) for line in (dataset/filename).read_text().splitlines()]
        assert rows and len({r["key"] for r in rows})==len(rows)
        for r in rows:
            assert tok.encode(r["text"],add_special_tokens=False) == r["input_ids"], r["key"]
            assert tok.decode(r["input_ids"],skip_special_tokens=False) == r["text"], r["key"]
            assert tok.decode(r["output_ids"],skip_special_tokens=True) == r["output"], r["key"]
            for t in r["top"]:
                assert tok.decode([t["token_id"]]) == t["token"]
            if r["frame"]=="native":
                assert tok.apply_chat_template([dict(role="user",content=r["user"])],
                          tokenize=False,add_generation_prompt=True) == r["text"]
        print(filename, len(rows), "prompt, completion and top token strings matched")
        if main and filename=="rows.jsonl":
            assert p.check_tokens(rows)==(8036,1825)
            by_key = {r["key"]:r for r in rows}
            changes = collections.Counter()
            for r in rows:
                if r["sep"]!="space":
                    continue
                ids1 = r["input_ids"]
                ids2 = by_key[r["key"].replace("/space/","/blank/")]["input_ids"]
                pair = [(a,b) for a,b in zip(ids1,ids2) if a!=b]
                changes[(len(ids2)-len(ids1), len(pair), tuple(pair[:2]))] += 1
            assert sum(changes.values()) == 330
            print("separator pairs by length change, differing positions and first substitutions",
                  changes.most_common())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("model", type=Path)
    args = cli.parse_args()
    check(args.data, args.model)
