"""Recheck both tokenization directions with a local tokenizer, without weights."""
import argparse
import hashlib
import json
from pathlib import Path


def check(dataset,model):
    from transformers import AutoTokenizer

    if not __debug__:
        raise RuntimeError("Run without -O")
    meta=json.loads((dataset/"meta.json").read_text())
    for name in ("tokenizer.json","tokenizer_config.json"):
        assert hashlib.sha256((model/name).read_bytes()).hexdigest()==meta["model_hashes"][name]
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    for ids in meta["label_ids"].values():
        assert all(tok.encode(label,add_special_tokens=False)==[idx] for label,idx in ids.items())
    phase=meta["phase"]
    expected={"open":420,"binary":280,"actual":140}[phase]
    for filename,count in [("rows.jsonl",expected),("scalar.jsonl",3*expected//140)]:
        rows=[json.loads(line) for line in (dataset/filename).read_text().splitlines()]
        assert len(rows)==len({r["key"] for r in rows})==count
        for r in rows:
            assert tok.encode(r["text"],add_special_tokens=False)==r["input_ids"],r["key"]
            assert tok.decode(r["input_ids"],skip_special_tokens=False)==r["text"],r["key"]
            assert tok.decode(r["output_ids"],skip_special_tokens=True)==r["output"],r["key"]
            for t in r["top"]:
                assert tok.decode([t["token_id"]])==t["token"]
            if r["frame"]=="native":
                assert tok.apply_chat_template([dict(role="user",content=r["user"])],
                          tokenize=False,add_generation_prompt=True)==r["text"]
        print(phase,filename,len(rows),"prompt, completion and top token strings matched")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("model",type=Path)
    args=cli.parse_args()
    check(args.data,args.model)
