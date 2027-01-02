"""Verify schedules, references and raw P3B transcripts, without a model."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT),str(HERE.parent/"phase3a")]

from experiments.phase3a import analyze as a
from experiments.phase3b import design as d

OLD_HASH = {"main":"eee3f51be05a9bbf635ec1a38c39045c4206e7a592b99f09fd0d4a0764ece190",
            "silent":"d1371a1b548d2301251440e0f6aa8cbc292396a248fd2390bbec24d8238551f6"}
FILES = {"phase3b_probe.py","experiments/phase3b/design.py","experiments/phase3b/PLAN.md",
         "experiments/phase3b/RUBRIC.md","experiments/phase3a/noun/design.py",
         "experiments/phase3a/silent/design.py","experiments/phase3a/score.py"}


def prior(main,silent):
    records={}
    for source,path in [("main",main),("silent",silent)]:
        assert a.sha(path/"rows.jsonl")==OLD_HASH[source]
        data=a.read(path/"rows.jsonl")
        records[source]={r["key"]:r for r in data}
        assert len(records[source])==len(data)==(660 if source=="main" else 340)
    return records


def metadata(folder,source,phase):
    meta=json.loads((folder/"meta.json").read_text())
    base=json.loads((source/"meta.json").read_text())
    assert meta["phase"]==phase
    assert set(meta)==set(base)|{"phase"}
    assert meta["stops"]==[128001,128009]
    assert meta["params"]==8030261248 and meta["model"]=="Meta-Llama-3-8B-Instruct"
    assert meta["device"]=="cpu" and meta["dtype"]=="torch.float16" and meta["threads"]==12
    assert meta["attention"]=="sdpa"
    for k,v in base.items():
        if k!="script_hashes":
            assert meta[k]==v,k
    assert set(meta["script_hashes"])==set(base["script_hashes"])|FILES
    for name,digest in meta["script_hashes"].items():
        assert a.sha(ROOT/name)==digest,name
    return meta


def row_check(r,meta):
    assert r["text"]==a.rendered(r)
    ids=r["output_ids"]
    assert 0<len(ids)<=r["cap"]
    assert r["stopped"]==(ids[-1] in meta["stops"])
    assert r["stopped"] or len(ids)==r["cap"]
    assert not set(meta["stops"]).intersection(ids[:-1])
    assert r["input_ids"][0]==128000 and all(type(v) is int and 0<=v<128256
                                              for v in r["input_ids"]+ids)
    assert 0<=r["code_mass"]<=1.00001
    assert all(0<=v["prob"]<=1 for v in r["top"])
    assert set(r["choice_logits"])==set(r["choice_p"])==set(meta["label_ids"].get(r["kind"],{}))
    assert all(math.isfinite(v) for v in r["choice_logits"].values())
    assert all(0<=v<=1 for v in r["choice_p"].values()) and sum(r["choice_p"].values())<=1.00001
    a.chosen_token(r)


def probe_check(rows,scalars,meta,phase,old):
    contrasts=d.check(rows,phase)
    by={r["key"]:r for r in rows}
    assert [r["key"] for r in scalars]==d.repeats(phase)
    checks=[]
    def pair(r,o,mode):
        assert r["input_ids"]==o["input_ids"] and r["text"]==o["text"]
        checks.append(dict(phase=phase,mode=mode,key=r["key"],reference=o["key"],
                           same_ids=r["output_ids"]==o["output_ids"],
                           same_text=r["output"]==o["output"],stopped=r["stopped"],
                           p_gap=abs(r["top"][0]["prob"]-o["top"][0]["prob"])))
    for group in d.batches(phase):
        width=max(len(by[r["key"]]["input_ids"]) for r in group)
        for ref in group:
            r=by[ref["key"]]
            assert r["batch_size"]==len(group)
            assert r["left_pad"]==width-len(r["input_ids"])
            row_check(r,meta)
            anchor=d.prior_key(r)
            if anchor:
                origin=old[anchor[0]][anchor[1]]
                assert origin["batch_size"]==r["batch_size"] and origin["left_pad"]==r["left_pad"]
                pair(r,origin,"anchor")
    for r in scalars:
        row_check(r,meta)
        assert r["batch_size"]==1 and r["left_pad"]==0
        target=by[r["key"]]
        assert all(r[k]==target[k] for k in next(d.batches(phase))[0])
        pair(r,target,"scalar")
    assert len(checks)==contrasts["anchors"]+len(scalars)
    info=dict(n=len(rows),stopped=sum(r["stopped"] for r in rows),
              ties=[r["key"] for r in rows if r["top"][0]["prob"]==r["top"][1]["prob"]],
              contrasts=contrasts,scalar=len(scalars),
              differences=[r["key"] for r in checks if not r["same_ids"] or not r["same_text"]])
    return by,checks,info


def verify(data,main,silent):
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    old=prior(main,silent)
    prior_inputs={r["text"] for panel in old.values() for r in panel.values()}
    all_rows,checks,stats={},{},{}
    for phase in d.PROBES:
        folder=data/phase
        meta=metadata(folder,main,phase)
        inputs=a.read(folder/"rows.jsonl")
        scalars=a.read(folder/"scalar.jsonl")
        by,checks[phase],stats[phase]=probe_check(inputs,scalars,meta,phase,old)
        for r in by.values():
            assert (r["text"] in prior_inputs)==bool(d.prior_key(r))
            assert r["key"] not in all_rows
            all_rows[r["key"]]=r
    assert len({r["text"] for r in all_rows.values()})==len(all_rows)==840
    repeats=[row for table in checks.values() for row in table]
    assert len(repeats)==198
    return all_rows,repeats,stats


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def transcripts(folder):
    for phase in d.PROBES:
        for name in ("rows.jsonl","scalar.jsonl","meta.json"):
            yield str(Path(phase)/name),a.sha(folder/phase/name)


def csv_out(path,rows):
    with path.open("w",newline="",encoding="utf-8") as dst:
        writer=csv.DictWriter(dst,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
