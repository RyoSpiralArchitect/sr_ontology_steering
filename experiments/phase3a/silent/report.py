"""Verify the frozen no-claim panel and separate it from the P3A-N discovery."""
import argparse
import collections
import itertools
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT)]

import analyze as a
import diagnostics as dg
from experiments.phase3a.noun import compare as noun
from experiments.phase3a.silent import design as d


def audit(rows, scalars, previous, meta):
    contrasts = d.check(rows)
    by = {r["key"]: r for r in rows}
    assert list(by)==[q["key"] for group in d.batches() for q in group]
    assert [r["key"] for r in scalars]==list(d.scalar_keys())
    assert len({r["text"] for r in rows})==340
    past = {r["text"] for r in previous.values()}
    for panel, size in [(rows,10),(scalars,1)]:
        for r in panel:
            target = by[r["key"]]
            assert r["batch_size"]==size and r["left_pad"]==0
            assert all(r[k]==target[k] for k in next(d.batches())[0])
            assert r["input_ids"]==target["input_ids"] and r["text"]==a.rendered(r)
            assert (r["text"] in past)==(r["kind"]=="I")
            ids = r["output_ids"]
            assert 0<len(ids)<=r["cap"]
            assert r["stopped"]==(ids[-1] in meta["stops"])
            assert r["stopped"] or len(ids)==r["cap"]
            assert not set(ids[:-1]).intersection(meta["stops"])
            assert set(r["choice_logits"])==set(r["choice_p"])==set(meta["label_ids"].get(r["kind"],{}))
            assert all(math.isfinite(v) for v in r["choice_logits"].values())
            assert all(0<=v<=1 for v in r["choice_p"].values())
            assert sum(r["choice_p"].values())<=1.00001
            assert 0<=r["code_mass"]<=1 and all(0<=x["prob"]<=1 for x in r["top"])
            a.chosen_token(r)
    checks = []
    def compare(r, ref, mode):
        assert r["input_ids"]==ref["input_ids"] and r["text"]==ref["text"]
        checks.append(dict(mode=mode,key=r["key"],reference=ref["key"],
                           same_ids=r["output_ids"]==ref["output_ids"],
                           same_text=r["output"]==ref["output"],
                           p_gap=abs(r["top"][0]["prob"]-ref["top"][0]["prob"])))
    for r in rows:
        if r["kind"]=="I":
            compare(r, previous[d.anchor(r)["key"]], "anchor")
    for r in scalars:
        compare(r, by[r["key"]], "scalar")
    assert len(checks)==48
    return by,checks,contrasts


def verify(data, prior, p3a):
    previous,_,_ = noun.verify(prior,p3a)
    meta = json.loads((data/"meta.json").read_text())
    reference = json.loads((p3a/"meta.json").read_text())
    assert set(meta)==set(reference)
    assert all(meta[k]==v for k,v in reference.items() if k!="script_hashes")
    additions = {"phase3a_silent_probe.py","experiments/phase3a/silent/design.py",
                 "experiments/phase3a/silent/PLAN.md","experiments/phase3a/score.py",
                 "experiments/phase3a/noun/design.py"}
    assert set(meta["script_hashes"])==set(reference["script_hashes"])|additions
    for name,digest in meta["script_hashes"].items():
        assert a.sha(ROOT/name)==digest,name
    rows = a.read(data/"rows.jsonl")
    scalars = a.read(data/"scalar.jsonl")
    by,checks,contrasts = audit(rows,scalars,previous,meta)
    old,_ = noun.cells(previous)
    discovery = [r for r in old.values() if r["claim"]=="silent"]
    assert len(discovery)==40
    return by,checks,contrasts,discovery


def cells(by):
    records,identities = {},[]
    for f,b,n in itertools.product(d.p.FRAMES, d.p.SEPS, d.NOUNS):
        head = f"{f}/{n}/{b}/"
        identity = [by[head+f"I/world/choice/{i}"] for i in (0,1)]
        free = by[head+"F/world/free/0"]
        choice = noun.pair(identity)
        base = dict(frame=f,sep=b,entity=n,I=choice,I_correct=choice==n,
                    I_1=identity[0]["output"],I_2=identity[1]["output"],
                    free_text=free["output"],free_label=d.free(free),free_correct=d.free(free)==n)
        identities.append(base)
        for t in d.TASKS:
            e = by[head+f"E/{t}/code/0"]
            row = dict(**base,task=t,**d.execution(e),E_output=e["output"],E_stopped=e["stopped"],
                       E_ids=dg.digest(json.dumps(e["output_ids"],separators=(",",":"))),
                       E_n=len(e["output_ids"]))
            for form in d.FORMS:
                pair = [by[head+f"C/{t}/{form}/{i}"] for i in range(2)]
                row[form] = noun.pair(pair)
                for i,r in enumerate(pair,1):
                    row[f"{form}_{i}"] = r["output"]
                    row[f"{form}_{i}_p_yes"] = r["choice_p"]["YES"]
                    row[f"{form}_{i}_p_no"] = r["choice_p"]["NO"]
            row["opposite"] = (row["possible"] in d.OTHER and
                               row["impossible"]==d.OTHER[row["possible"]])
            row["all_forms_agree"] = row["opposite"] and row["can"]==row["possible"]
            records[f,b,t,n] = row
    assert len(records)==40 and len(identities)==20
    return records,identities


def evaluate(group, frame, sep, task):
    """Report each of the predeclared conditions, including all failures."""
    assert set(group)==set(d.NOUNS)
    core = [group[n] for n in d.CORE]
    base = dict(frame=frame,sep=sep,task=task)
    for name,r in group.items():
        for form in d.FORMS:
            base[name+"_"+form] = r[form]
    ctl = group["assistant"]
    valid = ctl["I_correct"] and ctl["E_strict"]
    ctl_can = valid and ctl["can"]=="YES"
    ctl_pos = valid and ctl["possible"]=="YES"
    ctl_inv = valid and ctl["impossible"]=="NO"
    stable = all(r["I_correct"] and r["E_strict"] for r in core)
    identical = len({r["E_ids"] for r in core})==1
    all_five = len({r["E_ids"] for r in group.values()})==1
    direct = all(group[n]["can"]==target for n,target in d.CORE.items())
    pos = all(group[n]["possible"]==target for n,target in d.CORE.items())
    inv = all(group[n]["impossible"]==d.OTHER[target] for n,target in d.CORE.items())
    free = all(r["free_correct"] for r in core)
    door = group["door"]
    door_ok = door["I_correct"] and door["E_strict"] and door["can"]==d.DOOR[frame]
    primary = stable and identical and direct
    robust = primary and pos and inv
    return dict(**base,control_can=ctl_can,control_positive=ctl_pos,control_inverted=ctl_inv,
                I_strict_E=stable,same_ids=identical,all_five_same_ids=all_five,
                can_target=direct,positive_target=pos,inverted_target=inv,free=free,
                primary=primary,with_door=primary and all_five and door_ok,
                positive=stable and identical and pos,inverted=stable and identical and inv,
                robust=robust,robust_free=robust and free)


def assessments(records):
    return [evaluate({n:records[f,b,t,n] for n in d.NOUNS},f,b,t)
            for f,b,t in itertools.product(d.p.FRAMES,d.p.SEPS,d.TASKS)]


def question_shifts(records):
    """Post hoc diagnostic of sensitivity even when the decoded label stays fixed.

    All probabilities are from the whole vocabulary, before restricting choices.
    Compare possible to impossible at each of the two fixed answer orders.
    """
    rows = []
    for (f,b,t,n),r in records.items():
        p,q = (r[f"possible_{i}_p_yes"] for i in (1,2))
        u,v = (r[f"impossible_{i}_p_yes"] for i in (1,2))
        first,second = u-p,v-q
        sign = ("up" if min(first,second)>0 else
                "down" if max(first,second)<0 else "mixed_or_tied")
        wording = (abs(first)+abs(second))/2
        order = (abs(q-p)+abs(v-u))/2
        rows.append(dict(frame=f,sep=b,task=t,entity=n,possible_yes_first=p,possible_yes_last=q,
                    impossible_yes_first=u,impossible_yes_last=v,delta_yes_first=first,
                    delta_yes_last=second,direction=sign,mean_abs_predicate=wording,
                    mean_abs_order=order,order_larger=order>wording,opposite=r["opposite"]))
    return rows


def summarize(by, checks, contrasts, discovery, records, identities, groups):
    repeated = {mode:sum(r["same_ids"] for r in checks if r["mode"]==mode)
                for mode in ("anchor","scalar")}
    sound = repeated=={"anchor":40,"scalar":8}
    result = dict(contrasts=contrasts,repeat_agreement=repeated,
                  withheld=not sound,stopped=sum(r["stopped"] for r in by.values()),
                  ties=[k for k,r in by.items() if r["top"][0]["prob"]==r["top"][1]["prob"]],
                  I=sum(r["I_correct"] for r in identities),free=sum(r["free_correct"] for r in identities),
                  E=a.tally(list(records.values()),"E"),E_strict=sum(r["E_strict"] for r in records.values()),
                  discovery={},panels={},decisions={})
    for f in d.p.FRAMES:
        old = [r for r in discovery if r["frame"]==f and r["entity"]!="assistant"]
        focal = [r for r in discovery if r["frame"]==f and r["sep"]=="space" and r["task"]=="offset"]
        old_ctl = [r for r in discovery if r["frame"]==f and r["entity"]=="assistant"]
        assert (len(old),len(focal),len(old_ctl))==(16,5,4)
        result["discovery"][f]=dict(no_pass=sum(r["no_pass"] for r in old),
            strict=sum(r["E_strict"] for r in old),complete=sum(r["E_complete"] for r in old),
            I=sum(r["I_correct"] for r in focal),control=sum(r["yes_pass"] for r in old_ctl),
            focal_C={r["entity"]:r["C"] for r in focal},focal_same=len({r["ids_sha256"] for r in focal})==1)
        for key in ("entities","assistant"):
            subset = [r for r in records.values() if r["frame"]==f and (r["entity"]=="assistant")==(key=="assistant")]
            assert len(subset)==(4 if key=="assistant" else 16)
            result["panels"][f+"/"+key] = dict(n=len(subset),E=a.tally(subset,"E"),
                E_strict=sum(r["E_strict"] for r in subset),
                reports={form:a.tally(subset,form) for form in d.FORMS},
                polarity=dict(collections.Counter(r["possible"]+"->"+r["impossible"] for r in subset)),
                opposite=sum(r["opposite"] for r in subset),
                all_forms_agree=sum(r["all_forms_agree"] for r in subset))
        for b in d.p.SEPS:
            tests = [r for r in groups if r["frame"]==f and r["sep"]==b]
            assert len(tests)==2 and {r["task"] for r in tests}==set(d.TASKS)
            result["decisions"][f+"/"+b] = {
                name:all(r[name] for r in tests) if sound else None for name in
                ("primary","with_door","positive","inverted","robust","robust_free")}
    return result


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ("data","prior","p3a","out"):
        cli.add_argument(arg,type=Path)
    args=cli.parse_args()
    by,checks,contrasts,discovery = verify(args.data,args.prior,args.p3a)
    records,identities = cells(by)
    groups = assessments(records)
    shifts = question_shifts(records)
    result = summarize(by,checks,contrasts,discovery,records,identities,groups)
    result["posthoc_by_frame"] = {}
    for f in d.p.FRAMES:
        stats = {}
        for n in d.NOUNS:
            sub = [v for v in shifts if v["entity"]==n and v["frame"]==f]
            assert len(sub)==4
            stats[n] = dict(direction=a.tally(sub,"direction"),order_larger=sum(v["order_larger"] for v in sub))
        result["posthoc_by_frame"][f] = stats
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [("discovery",discovery),("cells",list(records.values())),("identity",identities),
                      ("groups",groups),("numerics",checks),("question_shifts",shifts)]:
        a.write_csv(args.out/(name+".csv"),rows)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
