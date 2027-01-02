"""After D4, distinguish printed fixed facts from tie-free answers. Do not revise any gate."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import literal


def case_tie(y, word):
    p = y["choice_p"]
    return (y["ties"][0] == 2 and all(t == 1 for t in y["ties"][1:])
            and p[word] == p[word.title()] == y["top_p"][0] == y["top_p"][1])


def records(raw, tables, stage):
    ref = {(x["key"],x["source"],x["arm"]):x for x in literal.load(tables/stage/"points.csv")
           if x["route"] == "F"}
    with (raw/stage/"batches.jsonl").open(encoding="utf-8") as f:
        for line in f:
            for rec in json.loads(line)["records"]:
                s = rec["spec"]
                if s["route"] != "F":
                    continue
                for y in rec["replies"]:
                    facts, tag, other, q = literal.world(s["inputs"][y["base"]]["user"])
                    route, probe, word = literal.request(q, facts, tag, other)
                    assert route == "F"
                    source = facts[tag]
                    row = ref.pop((s["key"],source,y["arm"]))
                    correct = literal.parse(y,q,facts,route,probe) == word
                    assert (row["original"],row["correct"]) == (word,str(correct))
                    yield dict(stage=stage, layout=s["layout"], source=source, key=s["key"], arm=y["arm"],
                               expected=word, emitted=y["output"], stopped=y["stopped"], correct=correct,
                               literal=y["output"].strip().lower()==word, tied=max(y["ties"])>1,
                               case_tie=case_tie(y,word))
    assert not ref


def analyze(raw, tables):
    checks = defaultdict(list)
    for stage in ("d3","d4b"):
        for x in records(raw,tables,stage):
            checks[stage,x["arm"]].append(x)
    counts, failed = [], []
    for (stage, arm), items in sorted(checks.items()):
        assert len(items) == 256
        flagged = [x for x in items if not x["correct"]]
        failed.extend(flagged)
        counts.append(dict(stage=stage, arm=arm, n=len(items), failed=len(flagged),
                           **{k:sum(r[k] for r in items) for k in ("correct","literal","stopped","tied","case_tie")},
                           failed_printed_case_tie=sum(r["literal"] and r["case_tie"] for r in flagged)))
    totals = dict(checked=sum(r["n"] for r in counts), strict_failures=len(failed),
                  printed_case_ties=sum(r["failed_printed_case_tie"] for r in counts))
    v.write(tables/"printed", dict(counts=counts, failed=failed), totals)
    return totals


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=literal.DEFAULT/"raw")
    cli.add_argument("--out", type=Path, default=literal.DEFAULT/"tables")
    args = cli.parse_args()
    print(analyze(args.raw,args.out))
