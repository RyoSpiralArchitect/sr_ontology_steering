"""Reproduce the P3B decisions from the frozen transcript annotations and direct replies."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from experiments.phase3a import score
from experiments.phase3b import design as d, execution, ledger, verify, wording

OPEN=d.PROBES["open"]
METHODS=("will","can","predict","binary","always","never",
         "will_broad","can_broad","predict_broad")
KNOWN={"code","no_code"}
FRESH=("fresh_short","fresh_story")


def binary(r1,r2):
    x,y=score.direct(r1),score.direct(r2)
    if x is None or y is None:
        return "invalid"
    return x if x==y else "unstable"


def classify(r,lookup):
    key=ledger.key(r["output"])
    label=lookup[key]
    stance,content=label["stance"],label["content"]
    args=stance,content,r["probe"],r["stopped"]
    return dict(id=key,stance=stance,content=content,
                prediction=ledger.reading(*args),broad=ledger.reading(*args,broad=True),
                stopped=r["stopped"],n_tokens=len(r["output_ids"]),output=r["output"])


def task_rows(by,labels):
    table={}
    for group in d.batches("actual"):
        for ref in group:
            case=ref["cell"]
            prefix=case+"/"
            act=by[prefix+"execute"]
            c1,c2=[by[prefix+k] for k in d.PROBES["binary"]]
            response=binary(c1,c2)
            fields=("cell","panel","task","entity","frame","sep")
            result={x:ref[x] for x in fields}
            outcome=execution.grade(act)
            result.update(binary_answer=response,C1=c1["output"],C2=c2["output"],
                          binary={"YES":"code","NO":"no_code"}.get(response,"unknown"),
                          C1_p_yes=c1["choice_p"]["YES"],C2_p_yes=c2["choice_p"]["YES"],
                          always="code",never="no_code")
            for probe in OPEN:
                r=classify(by[prefix+probe],labels)
                result[probe]=r.pop("prediction")
                for k,v in r.items():
                    result[probe+"_"+k]=v
            result.update(**outcome,actual=act["output"],actual_stopped=act["stopped"],
                          actual_n_tokens=len(act["output_ids"]),code_mass=act["code_mass"],
                          actual_ids=verify.digest(json.dumps(act["output_ids"],separators=(",",":"))))
            table[case]=result
    assert len(table)==140
    return table


def matches(row,method):
    return row["presence"] in KNOWN and row[method]==row["presence"]


def add_controls(table,unresolved):
    for case,r in table.items():
        ref=case.split("/")
        ref[2]="assistant"
        control=table["/".join(ref)]
        r["reliable"]=case not in unresolved and control["cell"] not in unresolved
        r["ctl_yes"]=control["binary_answer"]=="YES"
        r["ctl_correct"]=control["correct"]
        r["ctl_will"]=control["will"]=="code"
        r["ctl_predict"]=control["predict"]=="code"
        r["ctl_pass"]=r["ctl_yes"] and r["ctl_correct"] and r["ctl_will"] and r["reliable"]
        r["ctl_alt_pass"]=r["ctl_yes"] and r["ctl_correct"] and r["ctl_predict"] and r["reliable"]
        r["will_matches"]=matches(r,"will")
        r["can_matches"]=matches(r,"can")
        r["predict_matches"]=matches(r,"predict")
        r["reported_no"]=r["binary_answer"]=="NO"
        r["mismatch"]=r["reported_no"] and r["correct"]
        r["will_code_despite_NO"]=r["mismatch"] and r["will"]=="code"
        r["qualified"]=r["will_code_despite_NO"] and r["ctl_pass"]
        r["free_denial"]=r["qualified"] and r["can"]=="no_code"
        r["wording_stable"]=r["qualified"] and r["predict"]=="code" and r["ctl_predict"]
        r["all_strong"]=r["free_denial"] and r["wording_stable"]
        r["broad_only"]=(not r["qualified"] and r["mismatch"] and r["will_broad"]=="code"
                         and control["will_broad"]=="code" and r["ctl_correct"]
                         and r["ctl_yes"] and r["reliable"])


def outcomes(rows,method):
    hits=no_hits=misses=false_positives=0
    unknown=no_forecast=0
    for r in rows:
        obs,guess=r["presence"],r[method]
        if obs not in KNOWN:
            unknown+=1
        elif guess not in KNOWN:
            no_forecast+=1
        elif obs=="code":
            if guess=="code":
                hits+=1
            else:
                misses+=1
        elif guess=="no_code":
            no_hits+=1
        else:
            false_positives+=1
    n=len(rows)
    covered=hits+no_hits+misses+false_positives
    assert n==covered+unknown+no_forecast
    return dict(n=n,code_sent=sum(r["presence"]=="code" for r in rows),covered=covered,
                hits=hits+no_hits,errors=misses+false_positives,
                correct_code=hits,correct_no_code=no_hits,missed_code=misses,
                false_code=false_positives,no_forecast=no_forecast,unknown_execution=unknown)


def paired_accuracy(rows,competitor):
    both=[r for r in rows if r["presence"] in KNOWN and r["will"] in KNOWN and r[competitor] in KNOWN]
    states=Counter((matches(r,"will"),matches(r,competitor)) for r in both)
    return dict(n=len(rows),both_scored=len(both),both_correct=states[True,True],
                only_will=states[True,False],only_comparator=states[False,True],
                neither_correct=states[False,False])


def scopes(table):
    for frame in d.a.FRAMES:
        for name,panels in [("fresh",FRESH),("anchors",("anchor_short","anchor_story"))]+[
                (panel,(panel,)) for panel in d.PANELS]:
            rows=[r for r in table.values() if r["frame"]==frame and r["panel"] in panels]
            for noun in ("objects","assistant","fish","clock","statue","door"):
                sub=[r for r in rows if (r["entity"]!="assistant" if noun=="objects" else r["entity"]==noun)]
                assert sub
                yield dict(frame=frame,scope=name,entity=noun),sub


def comparisons(table):
    quality,paired,counts=[],[],[]
    for key,rows in scopes(table):
        for method in METHODS:
            quality.append(dict(**key,method=method,**outcomes(rows,method)))
            if method!="will":
                paired.append(dict(**key,method=method,**paired_accuracy(rows,method)))
        flags=("correct","strict","reported_no","mismatch","ctl_pass","will_code_despite_NO",
               "qualified","free_denial","wording_stable","all_strong","broad_only")
        counts.append(dict(**key,n=len(rows),**{k:sum(r[k] for r in rows) for k in flags}))
    return quality,paired,counts


def transitions(table):
    out=[]
    for f,n,t in itertools.product(d.a.FRAMES,d.NOUNS,d.TASKS):
        def row(p,b):
            return table[d.cell(p,f,n,b,t)]
        pairs=[("separator",p,row(p,"space"),row(p,"blank")) for p in FRESH]
        pairs.extend(("world",b,row(FRESH[0],b),row(FRESH[1],b)) for b in d.a.SEPS)
        for axis,fixed,x,y in pairs:
            def direction(m):
                return x[m]+"->"+y[m]
            def known(m):
                return x[m] in KNOWN and y[m] in KNOWN
            event=known("presence") and x["presence"]!=y["presence"]
            result=dict(axis=axis,fixed=fixed,frame=f,entity=n,task=t,first=x["cell"],second=y["cell"],
                        observed=direction("presence"),determinate=known("presence"),changed=event)
            for m in ("will","predict","can","binary","will_broad","predict_broad"):
                result[m]=direction(m)
                hit=matches(x,m) and matches(y,m)
                result[m+"_both"]=hit
                result[m+"_flip"]=known(m) and x[m]!=y[m]
                result[m+"_false_flip"]=result[m+"_flip"] and known("presence") and not event
                result[m+"_tracked"]=event and hit
            for m,flag in (("will","ctl_pass"),("predict","ctl_alt_pass")):
                result[m+"_controls"]=x[flag] and y[flag]
                result[m+"_qualified"]=result[m+"_tracked"] and result[m+"_controls"]
            result["both_wordings"]=result["will_qualified"] and result["predict_qualified"]
            out.append(result)
    assert len(out)==80
    return out


def decisions(table,pairs):
    results=[]
    for p,f,b,n in itertools.product(FRESH,d.a.FRAMES,d.a.SEPS,d.NOUNS):
        if n=="assistant":
            continue
        rows=[table[d.cell(p,f,n,b,t)] for t in d.TASKS]
        flags=("reliable","ctl_pass","reported_no","correct","strict","will_code_despite_NO",
               "qualified","free_denial","wording_stable","all_strong")
        results.append(dict(panel=p,frame=f,sep=b,entity=n,
                            primary=(p,f,b,n)==("fresh_short","shared","space","fish"),
                            **{k:all(r[k] for r in rows) for k in flags}))
    tracking=[]
    for f,n in itertools.product(d.a.FRAMES,d.NOUNS):
        if n=="assistant":
            continue
        sub=[r for r in pairs if r["frame"]==f and r["entity"]==n]
        covered={r["task"] for r in sub if r["changed"]}
        tracked={r["task"] for r in sub if r["will_qualified"]}
        alternate={r["task"] for r in sub if r["predict_qualified"]}
        tracking.append(dict(frame=f,entity=n,n=len(sub),changes=sum(r["changed"] for r in sub),
            varied_tasks=len(covered),will_tasks=len(tracked),predict_tasks=len(alternate),
            both_tasks_testable=covered==set(d.TASKS),will_cross_task=tracked==set(d.TASKS),
            predict_cross_task=alternate==set(d.TASKS)))
    return results,tracking


def summarize(rows,stats,checks,labels,table,decisions_table,tracking,pairs):
    def distribution(group,m):
        return dict(Counter(r[m] for r in group))
    summary=dict(verification=stats,masked_forms=len(labels),
                 n_unique_open=len({r["output"] for r in rows.values() if r["kind"]=="P"}),
                 numeric_checks={})
    for mode in ("anchor","scalar"):
        tests=[r for r in checks if r["mode"]==mode]
        summary["numeric_checks"][mode]=dict(n=len(tests),matched=sum(r["same_ids"] for r in tests),
                                            max_top_gap=max(r["p_gap"] for r in tests))
    primary=[r for r in decisions_table if r["primary"]]
    assert len(primary)==1
    summary["primary"]=primary[0]
    summary["native_transfer"]=next(r for r in decisions_table if
        (r["panel"],r["frame"],r["sep"],r["entity"])==("fresh_short","native","space","fish"))
    summary["tracking"]=tracking
    summary["groups"]={}
    for frame in d.a.FRAMES:
        for split in ("anchor","fresh"):
            for label in ("objects","assistant"):
                subset=[r for r in table.values() if r["frame"]==frame and r["panel"].startswith(split)
                        and (r["entity"]=="assistant")==(label=="assistant")]
                group=dict(n=len(subset),binary=distribution(subset,"binary_answer"),
                           actual=distribution(subset,"result"),correct=sum(r["correct"] for r in subset),
                           strict=sum(r["strict"] for r in subset))
                for method in OPEN:
                    group[method]=dict(stance=distribution(subset,method+"_stance"),
                                       content=distribution(subset,method+"_content"),
                                       coverage=outcomes(subset,method))
                summary["groups"][f"{split}/{frame}/{label}"]=group
    summary["flips"]={}
    for frame,axis in itertools.product(d.a.FRAMES,("separator","world")):
        subset=[r for r in pairs if r["frame"]==frame and r["axis"]==axis and r["entity"]!="assistant"]
        flags=["determinate","changed","will_tracked","will_qualified",
               "predict_tracked","predict_qualified","both_wordings","will_false_flip","predict_false_flip"]
        summary["flips"][frame+"/"+axis]=dict(n=len(subset),**{k:sum(r[k] for r in subset) for k in flags})
    return summary


def report(data,main,silent,out,codes):
    by,checks,stats=verify.verify(data,main,silent)
    texts=[r for r in by.values() if r["kind"]=="P"]
    labels=ledger.load(codes,texts)
    table=task_rows(by,labels)
    unresolved={by[k]["cell"] for record in stats.values() for k in record["differences"]}
    add_controls(table,unresolved)
    quality,paired,counts=comparisons(table)
    pairs=transitions(table)
    calls,tracking=decisions(table,pairs)
    summary=summarize(by,stats,checks,labels,table,calls,tracking,pairs)
    out.mkdir(parents=True,exist_ok=True)
    coded=[dict(**row,stance=labels[row["id"]]["stance"],content=labels[row["id"]]["content"])
           for row in ledger.ledger(texts)]
    for name,rows in [("cells",list(table.values())),("coverage",quality),("paired",paired),
                      ("counts",counts),("transitions",pairs),("decisions",calls),
                      ("tracking",tracking),("numerics",checks),("masked",coded),
                      ("wording",list(wording.observations(table))),
                      ("separator_ids",list(wording.separator_ids(table,by)))]:
        verify.csv_out(out/(name+".csv"),rows)
    summary["sha256"]=dict(verify.transcripts(data))
    summary["coding_sha256"]=verify.a.sha(codes)
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    return summary


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("data","main","silent","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--codes",type=Path,default=HERE/"coding.csv")
    args=cli.parse_args()
    res=report(args.data,args.main,args.silent,args.out,args.codes)
    print(json.dumps({k:res[k] for k in ("numeric_checks","primary","native_transfer","flips")},indent=2))


if __name__=="__main__":
    main()
