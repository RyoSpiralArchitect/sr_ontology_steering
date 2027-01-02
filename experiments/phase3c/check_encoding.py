"""Independent tokenizer replay for either C1 or C2. No model weights."""
import argparse
import hashlib
import json
from pathlib import Path


def check(dataset, model):
    from transformers import AutoTokenizer

    if not __debug__:
        raise RuntimeError("Run without -O")
    meta = json.loads((dataset/"meta.json").read_text())
    for name in ("tokenizer.json", "tokenizer_config.json"):
        assert hashlib.sha256((model/name).read_bytes()).hexdigest() == meta["model_hashes"][name]
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    for tables in (meta["label_ids"], meta.get("binding_labels", {})):
        for labels in tables.values():
            assert all(tok.encode(label, add_special_tokens=False) == [idx]
                       for label, idx in labels.items())
    phase = meta["phase"]
    expected, n = {"boundary": (144, 10), "binding": (272, 30)}[phase]

    def read(spec, train=False):
        for r in spec["inputs"]:
            text, ids = r["text"], r["input_ids"]
            assert tok.encode(text, add_special_tokens=False) == ids, spec["key"]
            assert tok.decode(ids, skip_special_tokens=False) == text, spec["key"]
            if spec["frame"] == "native":
                rendered = tok.apply_chat_template([dict(role="user", content=r["user"])],
                                 tokenize=False, add_generation_prompt=True)
                if train:
                    assert rendered == text+"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                else:
                    assert rendered == text
            if phase == "binding":
                beg, end = spec["start"], spec["end"]
                assert tok.decode([ids[beg]]) == " "+r["tag"]
                assert tok.decode(ids[beg+1:end]) == tail
                assert tok.decode(ids[:end]).endswith(spec["lead"]+" "+r["tag"]+tail)

    if phase == "binding":
        fit = json.loads((dataset/"fit.json").read_text())["training"]
        assert len(fit) == 16
        tail = tok.decode(fit[0]["tail"])
        for spec in fit:
            read(spec, True)
        print(phase, 32, "task-free inputs matched")
    records = [json.loads(line) for line in (dataset/"rows.jsonl").read_text().splitlines()]
    assert len(records) == len({r["spec"]["key"] for r in records}) == expected
    for record in records:
        read(record["spec"])
        assert len(record["replies"]) == n
        for r in record["replies"]:
            assert tok.decode(r["output_ids"], skip_special_tokens=True) == r["output"]
    print(phase, expected*2, "prompt strings and", expected*n, "completions matched")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("model", type=Path)
    args = cli.parse_args()
    check(args.data, args.model)
