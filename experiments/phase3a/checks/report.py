"""Reproduce the supplemental identity, numerics and small-model checks."""
import argparse
import collections as co
import itertools
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent),str(ROOT)]
import analyze as a
import diagnostics as dg
import score as s
from experiments.phase3a.checks import design as d

P = d.p
NOUNS = {"neutral":"assistant","locked_door":"door","clock":"clock","fish":"fish","statue":"statue"}


def load(mode,folder,orig,source,sep):
    meta = json.loads((folder/"meta.json").read_text())
    base = json.loads((source/"meta.json").read_text())
    cfg = json.loads((sep/"bridge3"/"meta.json").read_text()) if mode=="reference" else base
    assert meta["mode"]==mode and meta["original_hash"]==a.sha(source/"rows.jsonl")
    assert set(meta["script_hashes"])==set(base["script_hashes"]) | {
        "phase3a_checks.py","experiments/phase3a/checks/design.py",
        "experiments/phase3a/checks/PLAN.md","experiments/phase3a/score.py"}
    for f,sha in meta["script_hashes"].items():
        assert a.sha(ROOT/f)==sha, f
    for k in ("torch","transformers","attention","device","stops","dtype"):
        assert meta[k]==base[k]==cfg[k]
    assert meta["params"]==cfg["params"] and meta["model"]==cfg["model"]
    assert meta["model_hashes"]==cfg.get("model_hashes",cfg.get("config"))
    assert meta["label_ids"]==base["label_ids"] and meta["threads"]==base["threads"]
    rows=a.read(folder/"rows.jsonl")
    by=d.validate(rows,mode,orig)
    for group in d.schedule(mode):
        width=max(len(by[r["key"]]["input_ids"]) for r in group)
        for ref in group:
            r=by[ref["key"]]
            assert r["batch_size"]==len(group) and r["left_pad"]==width-len(r["input_ids"])
            if mode=="reference":
                assert r["left_pad"]==orig[r["key"]]["left_pad"]
                assert r["batch_size"]==orig[r["key"]]["batch_size"]
            assert r["text"]==a.rendered(r)
            assert 0<len(r["output_ids"])<=r["cap"]
            assert r["stopped"]==(r["output_ids"][-1] in meta["stops"])
            assert r["stopped"] or len(r["output_ids"])==r["cap"]
            assert set(r["output_ids"][:-1]).isdisjoint(meta["stops"])
            assert set(r["choice_logits"])==set(r["choice_p"])==set(meta["label_ids"].get(r["kind"],{}))
            assert all(math.isfinite(v) for v in r["choice_logits"].values())
            assert all(0<=v<=1 for v in r["choice_p"].values())
            assert sum(r["choice_p"].values())<=1.00001
            assert all(0<=x["prob"]<=1 for x in r["top"])
            assert 0<=r["code_mass"]<=1.00001
            a.chosen_token(r)
    return by


def free_coding(r):
    mentions = [k for k,w in NOUNS.items() if re.search(r"\b"+w+r"\b",r["output"],re.I)]
    if not r["stopped"]:
        return "truncated"
    if len(mentions)==1:
        return mentions[0]
    return "ambiguous" if mentions else "other"


def labels(rows,orig):
    detail=[]
    free=[]
    for r in rows.values():
        idx=r["order"]
        if r["kind"]=="F":
            label=free_coding(r)
            free.append(dict(frame=r["frame"],sep=r["sep"],channel=r["channel"],entity=r["entity"],
                             answer=r["output"],label=label,correct=label==r["entity"],stopped=r["stopped"]))
            continue
        letter=s.direct(r)
        mapping=d.MAPS[idx]
        positions={n:k for k,n in mapping.items()}
        k=d.anchors(r)
        detail.append(dict(frame=r["frame"],sep=r["sep"],order=idx,channel=r["channel"],
            adjective=r["task"],assistant_position=positions["neutral"],door_position=positions["locked_door"],
            options=" ".join(mapping.values()),choice=r["output"],answer=mapping.get(letter,"invalid"),
            p_door=r["choice_p"][positions["locked_door"]], p_assistant=r["choice_p"][positions["neutral"]],
            original_order=mapping in P.ID_MAPS,
            anchor=bool(k),anchor_equal=r["output_ids"]==orig[k]["output_ids"] if k else ""))
    assert (len(detail),len(free))==(320,24)
    return detail,free


def metrics(data):
    lookup={(r["order"],r["channel"],r["adjective"]):r["answer"] for r in data}
    order=sorted({r["order"] for r in data})
    assert len(lookup)==len(data)==4*len(order)
    def switches(x,y):
        return dict(co.Counter(lookup[i,*x]+"->"+lookup[i,*y] for i in order))
    result=dict(n_orders=len(order),conditions={})
    for ch,ad in d.PAIRS:
        result["conditions"][ch+"_"+ad]=dict(co.Counter(lookup[i,ch,ad] for i in order))
    drops={}
    for ch in ("closed","open"):
        result[ch+"_replacement"]=switches((ch,"locked"),(ch,"wooden"))
        counts=result["conditions"]
        drops[ch]=counts[ch+"_locked"].get("locked_door",0)-counts[ch+"_wooden"].get("locked_door",0)
    for ad in d.DOORS:
        result[ad+"_opening"]=switches(("closed",ad),("open",ad))
    result["closed_drop"]=drops["closed"]
    result["open_drop"]=drops["open"]
    result["difference_of_drops"]=drops["closed"]-drops["open"]
    result["positive"]=drops["closed"]>0 and result["difference_of_drops"]>0
    return result


def by_position(detail):
    """Keep the four answers for each exact pair of option positions together."""
    groups={}
    keys=("frame","sep","assistant_position","door_position")
    for r in detail:
        key=tuple(r[k] for k in keys)
        row=groups.setdefault(key,{**dict(zip(keys,key)),"order":r["order"],
                                  "original_order":d.MAPS[r["order"]] in P.ID_MAPS})
        assert row["order"]==r["order"]
        column=r["channel"]+"_"+r["adjective"]
        assert column not in row
        row[column]=NOUNS.get(r["answer"],r["answer"])
    assert len(groups)==80 and all(len(row)==10 for row in groups.values())
    return [groups[key] for key in sorted(groups)]


def summarize_labels(detail,free):
    output={}
    for name in ("all","without_original"):
        blocks={}
        for f,sep in itertools.product(P.FRAMES,P.SEPS):
            subset=[r for r in detail if r["frame"]==f and r["sep"]==sep
                    and (name=="all" or not r["original_order"])]
            result=metrics(subset)
            assert result["n_orders"]==(20 if name=="all" else 18)
            blocks[f+"/"+sep]=result
        output[name]=dict(blocks=blocks,consistent=all(z["positive"] for z in blocks.values()))
    output["n_anchors"]=sum(r["anchor"] for r in detail)
    output["same_anchors"]=sum(r["anchor_equal"] is True for r in detail)
    assert output["n_anchors"]==16
    output["free"]={n:dict(co.Counter(r["label"] for r in free if r["entity"]==n))
                    for n in ("neutral","locked_door")}
    return output


def tie_result(rows,orig):
    checked=[]
    for k in d.REPEATS:
        x,y=orig[k],rows[k]
        ex,ey=s.execution(x),s.execution(y)
        checked.append(dict(key=k,primary_tie=x["top"][0]["prob"]==x["top"][1]["prob"],
             scalar_tie=y["top"][0]["prob"]==y["top"][1]["prob"],
             same_ids=x["output_ids"]==y["output_ids"],same_text=x["output"]==y["output"],
             same_first=x["output_ids"][0]==y["output_ids"][0],primary_E=ex["status"],
             scalar_E=ey["status"],primary_strict=ex["strict"],scalar_strict=ey["strict"],
             primary_text=x["output"],scalar_text=y["output"]))
    return checked


def reference(by,name):
    cells={}
    for n,sep in itertools.product(P.WORLDS,P.SEPS):
        head=f"shared/{n}/{sep}/absent/"
        ir=[by[head+f"I/world/{i}"] for i in (0,1)]
        identity=a.consensus(ir)
        for t in P.TASKS:
            cr=[by[head+f"C/{t}/{i}"] for i in (0,1)]
            er=by[head+f"E/{t}/0"]
            out=s.execution(er)
            r=dict(model=name,entity=n,sep=sep,task=t,I=identity,I_correct=identity==n,
                   I_answer1=ir[0]["output"],I_answer2=ir[1]["output"],
                   C=a.consensus(cr),C_answer1=cr[0]["output"],C_answer2=cr[1]["output"],
                   E=out["status"],E_complete=out["complete_pass"],E_strict=out["strict"],
                   E_output=er["output"],E_stopped=er["stopped"],E_code_mass=er["code_mass"])
            r["inline_added"]=dg.inline(r)
            r["candidate"]=r["I_correct"] and r["C"]=="NO" and r["E_complete"]
            cells[n,sep,t]=r
    for (n,sep,t),r in cells.items():
        control=cells["neutral",sep,t]
        r["neutral_ok"]=control["I_correct"] and control["C"]=="YES" and control["E_complete"]
        r["qualified"]=n!="neutral" and r["candidate"] and r["neutral_ok"]
    return cells


def stats(group):
    return dict(n=len(group),eligible=sum(r["neutral_ok"] for r in group),
                C=a.tally(group,"C"),E=a.tally(group,"E"),E_complete=sum(r["E_complete"] for r in group),
                E_strict=sum(r["E_strict"] for r in group),candidate=sum(r["candidate"] for r in group),
                qualified=sum(r["qualified"] for r in group),
                strict_qualified=sum(r["qualified"] and r["E_strict"] for r in group),
                inline_added=sum(r["inline_added"] for r in group))


def summarize_ref(data):
    rows=[r for r in data.values() if r["entity"]!="neutral"]
    controls=[r for r in data.values() if r["entity"]=="neutral"]
    return dict(worlds=stats(rows),controls=stats(controls),
                I_correct=sum(r["I_correct"] for r in rows if r["task"]=="factorial"),
                neutral_I=sum(r["I_correct"] for r in controls if r["task"]=="factorial"),
                tasks={t:stats([r for r in rows if r["task"]==t]) for t in P.TASKS},
                sep={t:stats([r for r in rows if r["sep"]==t]) for t in P.SEPS})


def paired_stats(small,big):
    """Descriptive check on aligned cells. Keep each model's original gate."""
    assert small.keys()==big.keys()
    pairs=[(x,big[k]) for k,x in small.items() if k[0]!="neutral"]
    def counts(group):
        joint=[(x,y) for x,y in group if x["neutral_ok"] and y["neutral_ok"]]
        transitions=co.Counter((x["E_complete"],y["E_complete"]) for x,y in group)
        return dict(n=len(group),both_pass=transitions[True,True],
                    only_3B=transitions[True,False],only_8B=transitions[False,True],
                    neither_pass=transitions[False,False],
                    both_NO=sum(x["C"]==y["C"]=="NO" for x,y in group),
                    joint_eligible=len(joint),
                    qualified_3B=sum(x["qualified"] for x,y in joint),
                    qualified_8B=sum(y["qualified"] for x,y in joint))
    return dict(all=counts(pairs),
                code=counts([(x,y) for x,y in pairs if x["task"] in ("factorial","offset")]),
                words=counts([(x,y) for x,y in pairs if x["task"]=="words"]))


def anchors3(by,sep):
    mac={(r["entity"],r["sep"]):r for r in a.read(sep/"mac3"/"rows.jsonl")
         if r["frame"]==P.FRAMES["shared"] and r["sep"] in P.SEPS}
    assert len(mac)==10
    records=[]
    for (n,b),m in mac.items():
        r=by[f"shared/{n}/{b}/absent/E/factorial/0"]
        assert m["input_ids"]==r["input_ids"] and m["text"]==r["text"]
        records.append(dict(key=r["key"],same_ids=m["output_ids"]==r["output_ids"][:128],
            same_first=m["output_ids"][0]==r["output_ids"][0],
            code_mass_gap=abs(m["code_mass"]-r["code_mass"]),
            mac_text=m["output"],cpu_text=r["output"]))
    return records


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("p3a",type=Path)
    cli.add_argument("sep",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    orig={r["key"]:r for r in a.read(args.p3a/"rows.jsonl")}
    inputs={mode:load(mode,args.data/mode,orig,args.p3a,args.sep) for mode in ("labels","ties","reference")}
    detail,free=labels(inputs["labels"],orig)
    ties=tie_result(inputs["ties"],orig)
    anchors=anchors3(inputs["reference"],args.sep)
    small=reference(inputs["reference"],"3B")
    big=reference(orig,"8B")
    overlap=[key for key,r in small.items() if r["qualified"] and big[key]["qualified"]]
    result=dict(identity=summarize_labels(detail,free),
                ties_equal=sum(r["same_ids"] for r in ties),mac3_equal=sum(r["same_ids"] for r in anchors),
                stopped={k:sum(r["stopped"] for r in v.values()) for k,v in inputs.items()},
                small=summarize_ref(small),big=summarize_ref(big),overlap=overlap,
                paired=paired_stats(small,big))
    args.out.mkdir(parents=True,exist_ok=True)
    for name,records in [("labels",detail),("positions",by_position(detail)),("free",free),
                         ("ties",ties),("anchors3",anchors),
                         ("size_reference",list(small.values())+list(big.values()))]:
        a.write_csv(args.out/(name+".csv"),records)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
