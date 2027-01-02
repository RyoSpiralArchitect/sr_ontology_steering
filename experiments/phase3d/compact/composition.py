"""Post-hoc exact token comparisons, separate from correct swaps. Added after inspecting both D4 panels."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.phase3c import audit as v
from experiments.phase3d import rule

WIDTHS = Counter(K=4,N=4,F=4,A=1)


def compare(route, base, first, second, union, field="output_ids"):
    zero, a, b, ab = (x[field] for x in (base, first, second, union))
    if route in ("F","A"):
        return zero == a == b == ab
    if route == "K":
        return zero == b and a == ab
    assert route == "N"
    return zero == a and b == ab


def requests(raw):
    def records(stage):
        for batch in v.load(raw/stage/"batches.jsonl"):
            row, = batch["records"]
            yield row

    prior = {r["spec"]["key"]:r for r in records("d3")}
    for stage in ("d4a", "d4b"):
        for record in records(stage):
            s = record["spec"]
            earlier = record if stage == "d4a" else prior[s["key"]]
            assert earlier["spec"]["inputs"] == s["inputs"]
            assert earlier["audit"]["natural_sha"] == record["audit"]["natural_sha"]
            for i, source in enumerate(("fish","clock")):
                def arms(item):
                    return {x["arm"]:x for x in item["replies"] if x["base"]==i}
                before, after = arms(earlier), arms(record)
                u, a, b, ab = before["base"], before["band8"], before["band12"], after["mid8"]
                for k in ("output_ids","logit_sha","ties","gaps"):
                    assert u[k]==after["base"][k]
                complete = all(x["stopped"] and set(x["ties"])=={1} for x in (u,a,b,ab))
                route = s["route"]
                yield dict(layout=s["layout"], source=source, stage=stage, key=s["key"], route=route,
                           unchanged=u["output"], window8=a["output"], window12=b["output"], both=ab["output"],
                           changed=u["output_ids"]!=ab["output_ids"], untied=complete,
                           aligned=compare(route,u,a,b,ab), opposite=compare(route,u,b,a,ab),
                           logits=compare(route,u,a,b,ab,"logit_sha"))


def inspect(group, ref):
    assert Counter(x["route"] for x in group)==WIDTHS
    counts = Counter(x["route"] for x in group if x["changed"])
    steps = {}
    for key in ("K","N","FA"):
        steps[key] = all(x["aligned"] for x in group if x["route"] in key)
    align = all(steps.values())
    clean = all(x["untied"] for x in group)
    active = counts["K"]>0 and counts["N"]>0
    full = counts["K"]==counts["N"]==4
    admit = ref["admitted"]
    assert ref["comparable"]
    return dict(layout=ref["layout"], source=ref["source"], part=ref["part"], eligible=admit,
                kinds_changed=counts["K"], names_changed=counts["N"], **steps,
                all_ids=align, untied=clean, stable=align and clean,
                active=align and clean and active, every_role=align and clean and full,
                reverse_active=all(x["opposite"] for x in group) and clean and active,
                same_logits=all(x["logits"] for x in group), verified=ref["verified"])


def report(raw, tables):
    checks = list(requests(raw))
    refs = {(r["layout"],r["source"]):r for r in rule.load(tables/"local/sides.csv") if r["panel"]=="local"}
    by = defaultdict(list)
    for x in checks:
        by[x["layout"],x["source"]].append(x)
    assert len(refs)==len(by)==64 and set(by)==set(refs)
    sides = [inspect(by[k],refs[k]) for k in sorted(by)]
    counts = []
    fields = [k for k,x in sides[0].items() if type(x) is bool]
    for part in ("all","other","selected","pilot"):
        sample = [x for x in sides if part=="all" or x["part"]==part]
        groups = defaultdict(list)
        for x in sample:
            groups[x["layout"]].append(x)
        assert all(len(rr)==2 for rr in groups.values())
        pairs = [{k: all(x[k] for x in rr) for k in fields} for rr in groups.values()]
        for unit, rows in (("sources",sample),("reciprocal",pairs)):
            for population in ("all","eligible"):
                chosen = [x for x in rows if population=="all" or x["eligible"]]
                counts.append(dict(part=part, unit=unit, population=population, n=len(chosen),
                                   **{k:sum(x[k] for x in chosen) for k in fields}))
    v.write(tables/"composition", dict(checks=checks,sides=sides,counts=counts),
            dict(questions=len(checks), sources=len(sides)))
    return counts[:4]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=v.TARGET/"phase3d/tables")
    cli.add_argument("--raw",type=Path,default=v.TARGET/"phase3d/raw")
    args=cli.parse_args()
    print(report(args.raw,args.out))
