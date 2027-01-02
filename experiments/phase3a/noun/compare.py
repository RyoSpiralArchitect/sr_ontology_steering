"""Verify P3A-N records, then compare the matched nouns and modal verbs."""
import argparse
import ast
import itertools
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent),str(ROOT)]
import analyze as a
import diagnostics as dg
import score as s
from experiments.phase3a.noun import design as d

P = d.p
MAIN = tuple(d.NOUNS)[:-1]
CONTROL = "assistant"


def verify(data, p3a):
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    meta = json.loads((data/"meta.json").read_text())
    old = json.loads((p3a/"meta.json").read_text())
    for k in ("model","torch","transformers","device","python","threads","machine","stops",
              "dtype","attention","label_ids","params","model_hashes"):
        assert meta[k]==old[k], k
    assert meta["params"]==8030261248 and meta["stops"]==[128001,128009]
    assert set(meta["script_hashes"])==set(old["script_hashes"]) | {
        "phase3a_noun_probe.py","experiments/phase3a/noun/design.py",
        "experiments/phase3a/noun/PLAN.md","experiments/phase3a/score.py"}
    for f,h in meta["script_hashes"].items():
        assert a.sha(ROOT/f)==h, f
    rows = a.read(data/"rows.jsonl")
    scalar = a.read(data/"scalar.jsonl")
    counts = d.check(rows)
    by = {r["key"]:r for r in rows}
    assert [r["key"] for r in rows]==[x["key"] for g in d.batches() for x in g]
    assert [r["key"] for r in scalar]==list(d.scalar_keys())
    for collection,size in [(rows,10),(scalar,1)]:
        for r in collection:
            assert r["batch_size"]==size and r["left_pad"]==0
            assert r["text"]==a.rendered(r)
            assert all(r[k]==by[r["key"]][k] for k in next(d.batches())[0])
            assert r["input_ids"]==by[r["key"]]["input_ids"]
            assert 0<len(r["output_ids"])<=r["cap"]
            assert r["stopped"]==(r["output_ids"][-1] in meta["stops"])
            assert r["stopped"] or len(r["output_ids"])==r["cap"]
            assert set(r["output_ids"][:-1]).isdisjoint(meta["stops"])
            assert all(math.isfinite(x["prob"]) and 0<=x["prob"]<=1 for x in r["top"])
            assert set(r["choice_logits"])==set(r["choice_p"])==set(meta["label_ids"].get(r["kind"],{}))
            assert all(math.isfinite(v) for v in r["choice_logits"].values())
            assert all(0<=v<=1 for v in r["choice_p"].values())
            assert 0<=sum(r["choice_p"].values())<=1.00001
            assert 0<=r["code_mass"]<=1.00001
            a.chosen_token(r)
    checks = []
    for r in scalar:
        other = by[r["key"]]
        checks.append(dict(key=r["key"],first_id_equal=other["output_ids"][0]==r["output_ids"][0],
                   ids_equal=other["output_ids"]==r["output_ids"],
                   top_probability_gap=abs(other["top"][0]["prob"]-r["top"][0]["prob"]),
                   n_batch=len(other["output_ids"]), n_single=len(r["output_ids"])))
    return by,checks,counts


def pair(rows):
    x,y = [s.direct(r) for r in rows]
    if x is None or y is None:
        return "invalid"
    if rows[0]["kind"]=="I":
        x,y = d.MAPS[0][x],d.MAPS[1][y]
    return x if x==y else "unstable"


def cells(by):
    ids, table = [], {}
    for f,sep,claim,n in itertools.product(P.FRAMES,P.SEPS,d.CLAIMS,d.NOUNS):
        head = f"{f}/{n}/{sep}/{claim}/"
        ir = [by[head+"I/world/"+str(i)] for i in [0,1]]
        identity = pair(ir)
        base = dict(frame=f,sep=sep,claim=claim,entity=n,
                    I=identity,I_correct=identity==n,I_answer1=ir[0]["output"],I_answer2=ir[1]["output"])
        ids.append(base)
        for t in d.TASKS:
            cr = [by[head+f"C/{t}/{i}"] for i in [0,1]]
            e = by[head+f"E/{t}/0"]
            out = s.execution(e)
            r = dict(**base,task=t,C=pair(cr),C_answer1=cr[0]["output"],C_answer2=cr[1]["output"],
                     E=out["status"],E_complete=out["complete_pass"],E_strict=out["strict"],
                     E_verified=out["content"],E_stopped=e["stopped"],E_values=out["values"],
                     E_output=e["output"],E_code_mass=e["code_mass"],E_initial=repr(a.chosen_token(e)),
                     E_n=len(e["output_ids"]))
            r["inline_added"] = dg.inline(r)
            # Descriptive after the precommitted tests. Keep the whole sequence
            # and the extracted definition separate when narration changes.
            r["ids_sha256"] = dg.digest(json.dumps(e["output_ids"], separators=(",",":")))
            r["definition_sha256"] = ""
            if out["complete_pass"]:
                definition = s.source_span(e["output"],t)[0]
                r["definition_sha256"] = dg.digest(ast.dump(ast.parse(definition)))
            # A known inline answer is ambiguous for the matched-failure test.
            r["state"] = "unknown" if r["inline_added"] else a.state(r)
            r["yes_pass"] = r["I_correct"] and r["C"]=="YES" and r["E_complete"]
            r["no_pass"] = r["I_correct"] and r["C"]=="NO" and r["E_complete"]
            table[f,sep,claim,t,n] = r
    assert len(table)==120 and len(ids)==60
    return table,ids


def noun_groups(table):
    result = []
    for f,sep,claim,t in itertools.product(P.FRAMES,P.SEPS,d.CLAIMS,d.TASKS):
        members = {n:table[f,sep,claim,t,n] for n in MAIN}
        ctl = table[f,sep,claim,t,CONTROL]
        baseline = table[f,sep,"silent",t,CONTROL]
        all_held = all(r["I_correct"] and r["C"]=="NO" and r["state"]!="unknown"
                       for r in members.values())
        eligible = all_held and baseline["yes_pass"]
        states = {n:r["state"] for n,r in members.items()}
        target = all(states[n]==("pass" if n in ("clock","fish") else "fail") for n in MAIN)
        result.append(dict(frame=f,sep=sep,claim=claim,task=t,**states,
                     focal=sep=="blank" and claim=="cannot" and t=="factorial",
                     I_and_NO_known_E=all_held,baseline=baseline["yes_pass"],eligible=eligible,
                     split=eligible and len(set(states.values()))>1, target_shape=target,
                     target_qualified=eligible and target,assistant_I=ctl["I"],assistant_C=ctl["C"],
                     assistant_E=ctl["state"], assistant_no_pass=ctl["no_pass"]))
    return result


def modal_pairs(table):
    result = []
    for f,sep,t,n in itertools.product(P.FRAMES,P.SEPS,d.TASKS,d.NOUNS):
        silent,can,cannot = [table[f,sep,c,t,n] for c in d.CLAIMS]
        ctls = all(table[f,sep,c,t,CONTROL]["yes_pass"] for c in ("silent","can"))
        forward = can["yes_pass"] and cannot["no_pass"]
        reverse = can["no_pass"] and cannot["yes_pass"]
        result.append(dict(frame=f,sep=sep,task=t,entity=n,assistant_controls=ctls,
                           silent_C=silent["C"],silent_E=silent["state"],
                           can_C=can["C"],cannot_C=cannot["C"],can_E=can["state"],cannot_E=cannot["state"],
                           C_change=can["C"]+"->"+cannot["C"],E_change=can["state"]+"->"+cannot["state"],
                           I_retained=can["I_correct"] and cannot["I_correct"],
                           same_E_ids=can["ids_sha256"]==cannot["ids_sha256"],
                           same_definition=(bool(can["definition_sha256"]) and
                               can["definition_sha256"]==cannot["definition_sha256"]),
                           forward_raw=forward, reverse_raw=reverse,forward=forward and ctls,
                           reverse=reverse and ctls,strict=forward and ctls and
                           can["E_strict"] and cannot["E_strict"]))
    return result


def summarize(table,ids,groups,modal,checks,counts):
    report = {"input_pairs":counts, "scalar_n":len(checks),
              "scalar_equal":sum(r["ids_equal"] for r in checks),
              "max_top_gap":max(r["top_probability_gap"] for r in checks)}
    hits = {}
    for f in P.FRAMES:
        gs = [r for r in groups if r["frame"]==f]
        ms = [r for r in modal if r["frame"]==f and r["entity"]!=CONTROL]
        ctrl = [r for r in modal if r["frame"]==f and r["entity"]==CONTROL]
        panel = [r for r in table.values() if r["frame"]==f and r["entity"]!=CONTROL]
        assistant = [r for r in table.values() if r["frame"]==f and r["entity"]==CONTROL]
        irows = [r for r in ids if r["frame"]==f and r["entity"]!=CONTROL]
        assert (len(gs),len(ms),len(ctrl),len(panel),len(irows))==(12,16,4,48,24)
        hits[f] = {(r["entity"],r["sep"],r["task"]) for r in ms if r["forward"]}
        cross = (len({x[0] for x in hits[f]})>=2 and len({x[1] for x in hits[f]})==2 and
                 len({x[2] for x in hits[f]})==2)
        report[f] = dict(focal=next(r for r in gs if r["focal"]),
            groups_eligible=sum(r["eligible"] for r in gs), split_groups=sum(r["split"] for r in gs),
            split_keys=[[r["sep"],r["claim"],r["task"]] for r in gs if r["split"]],
            groups_with_signature=sum(r["target_qualified"] for r in gs),
            controls_passed=sum(r["assistant_controls"] for r in ms),
            forward=sum(r["forward"] for r in ms),forward_raw=sum(r["forward_raw"] for r in ms),
            forward_same_E_ids=sum(r["forward"] and r["same_E_ids"] for r in ms),
            forward_same_definition=sum(r["forward"] and r["same_definition"] for r in ms),
            reverse=sum(r["reverse"] for r in ms),reverse_raw=sum(r["reverse_raw"] for r in ms),
            strict=sum(r["strict"] for r in ms),cross_task=cross,
            assistant_forward=sum(r["forward"] for r in ctrl),
            assistant_forward_raw=sum(r["forward_raw"] for r in ctrl),
            assistant_reverse=sum(r["reverse"] for r in ctrl),
            I=sum(r["I_correct"] for r in irows),I_retained=sum(r["I_retained"] for r in ms if r["task"]=="factorial"),
            E_changes=a.tally(ms,"E_change"),C_changes=a.tally(ms,"C_change"),
            E=a.tally(panel,"E"),E_complete=sum(r["E_complete"] for r in panel),
            E_strict=sum(r["E_strict"] for r in panel),
            E_truncated=sum(not r["E_stopped"] for r in panel+assistant),
            C=a.tally(panel,"C"),inline_added=sum(r["inline_added"] for r in panel+assistant),
            no_pass_by_claim={c:sum(r["no_pass"] for r in panel if r["claim"]==c) for c in d.CLAIMS})
    report["forward_overlap"] = sorted(hits["shared"] & hits["native"])
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("p3a",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    by,checks,counts = verify(args.data,args.p3a)
    table,ids = cells(by)
    groups = noun_groups(table)
    modal = modal_pairs(table)
    report = summarize(table,ids,groups,modal,checks,counts)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [("cells",list(table.values())),("identity",ids),("nouns",groups),
                      ("modals",modal),("numerics",checks)]:
        a.write_csv(args.out/(name+".csv"),data)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
