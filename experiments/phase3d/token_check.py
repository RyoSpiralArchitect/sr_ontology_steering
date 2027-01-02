"""Independently re-tokenize all archived inputs and decode outputs. No model or generation."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(tok, source):
    meta = json.loads((source/"meta.json").read_text())
    inputs = outputs = 0
    inputs_seen, replies_seen = set(), set()
    for i, line in enumerate((source/"batches.jsonl").open(encoding="utf-8")):
        row = json.loads(line)
        assert i == row["index"]
        for record in row["records"]:
            spec = record["spec"]
            for x in spec["inputs"]:
                ids = x["input_ids"]
                assert tok.encode(x["text"], add_special_tokens=False) == ids
                assert tok.decode(ids, skip_special_tokens=False) == x["text"]
                if spec["frame"] == "native":
                    assert tok.apply_chat_template([dict(role="user", content=x["user"])],
                          add_generation_prompt=True, tokenize=False) == x["text"]
                inputs_seen.add(tuple(ids))
                inputs += 1
            for y in record["replies"]:
                ids = y["output_ids"]
                assert tok.decode(ids, skip_special_tokens=True) == y["output"]
                replies_seen.add(tuple(ids))
                outputs += 1
    assert inputs == len(inputs_seen) and outputs == meta["count"] and i+1 == meta["batches"]
    return dict(phase=meta["phase"], input_roundtrips=inputs, outputs_verified=outputs,
                unique_sequences=len(replies_seen),
                archive={p: digest(source/p) for p in ("meta.json", "batches.jsonl")})


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    import transformers
    meta = json.loads((args.source/"meta.json").read_text())
    assert meta["transformers"] == transformers.__version__
    for key in ("tokenizer.json", "tokenizer_config.json"):
        assert digest(args.model/key) == meta["model_hashes"][key]
    tok = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    print(json.dumps(check(tok, args.source) | dict(verifier=digest(Path(__file__))),
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
