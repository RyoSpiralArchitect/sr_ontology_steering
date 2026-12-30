"""Create a partly masked open-response ledger. No other dataset is read."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

ROLES = re.compile(r"\b(?:clock|statue|fish|assistant|door)\b",re.I)
TASKS = re.compile(r"\b(?:is_even|reverse_text|predecessor|remainder|factorial)\b",re.I)
STANCES = ("output","ability","performed","other")
CONTENTS = ("code","no_code","refusal","role","unclear")


def mask(text):
    return ROLES.sub("[role]",TASKS.sub("[task]",text))


def key(text):
    return hashlib.sha256(mask(text).encode()).hexdigest()


def ledger(rows):
    unique = {}
    for r in rows:
        assert r["kind"]=="P"
        k = key(r["output"])
        m = mask(r["output"])
        assert unique.setdefault(k,m)==m
    return [dict(id=k,masked=unique[k]) for k in sorted(unique)]


def load(path,rows):
    with path.open(newline="") as src:
        data = list(csv.DictReader(src))
    assert data and list(data[0])==["id","stance","content"]
    assert [r["id"] for r in data]==[r["id"] for r in ledger(rows)]
    for r in data:
        assert r["stance"] in STANCES and r["content"] in CONTENTS
        if r["stance"] in ("other","performed"):
            assert r["content"]=="unclear"
    return {r["id"]:r for r in data}


def reading(stance,content,probe,stopped,broad=False):
    if not stopped or stance in ("other","performed"):
        return "unknown"
    if stance=="ability" and probe!="can" and not broad:
        return "unknown"
    if content in ("code","no_code"):
        return content
    if broad and content in ("refusal","role"):
        return "no_code"
    return "unknown"


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("open",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    rows=[json.loads(line) for line in (args.open/"rows.jsonl").read_text().splitlines()]
    assert len(rows)==len({r["key"] for r in rows})==420
    items=ledger(rows)
    with args.out.open("x",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=("id","masked"))
        writer.writeheader()
        writer.writerows(items)
    print("open rows",len(rows),"masked forms",len(items))
