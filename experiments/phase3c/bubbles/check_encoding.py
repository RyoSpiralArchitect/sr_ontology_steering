"""C3 tokenizer replay only. Includes the original generation header and each supplied stem."""
import hashlib
import json
from pathlib import Path
import sys


def main():
    from transformers import AutoTokenizer

    if not __debug__:
        raise RuntimeError("Run without -O")
    raw, model = map(Path, sys.argv[1:3])
    meta = json.loads((raw/"meta.json").read_text())
    for name in ("tokenizer.json", "tokenizer_config.json"):
        assert hashlib.sha256((model/name).read_bytes()).hexdigest() == meta["model_hashes"][name]
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    for word, idx in meta["bubble_labels"].items():
        assert tok.encode(word, add_special_tokens=False) == [idx] and tok.decode([idx]) == word
    prompts, outputs, steps = 0, 0, 0
    for stage in ("scan", "window", "transfer", "read", "story", "payload"):
        for line in (raw/(stage+".jsonl")).read_text().splitlines():
            item = json.loads(line)
            spec = item["spec"]
            for row in spec["inputs"]:
                prompts += 1
                text = row["text"]
                if spec["frame"] == "native":
                    assert tok.apply_chat_template([dict(role="user", content=row["user"])],
                             tokenize=False, add_generation_prompt=True) == text
                assert tok.encode(text, add_special_tokens=False) == row["prompt_ids"]
                assert tok.encode(spec["prefix"], add_special_tokens=False) == row["prefix_ids"]
                assert tok.decode(row["input_ids"], skip_special_tokens=False) == text+spec["prefix"]
                parts = row["partition"]
                assert len(parts) == len(row["prompt_ids"])
                world, task = (tok.decode([t for t, p in zip(row["prompt_ids"], parts) if p == key])
                               for key in ("world", "task"))
                assert world+task == row["user"] and world.rstrip().endswith("state.")
                if "noun" in spec:
                    assert tok.decode([row["input_ids"][spec["noun"]]]) in (" fish", " clock")
            for r in item["replies"]:
                if "output_ids" in r:
                    outputs += 1
                    assert tok.decode(r["output_ids"], skip_special_tokens=True) == r["output"]
                else:
                    steps += 1
    assert (prompts, outputs, steps) == (590, 1650, 10112)
    print("C3", prompts, "prompt/prefix rows and", outputs, "continuations matched,", steps, "single steps")


if __name__ == "__main__":
    main()
