"""Descriptive audit after D1. Does a wrong H/J request still favor the right name?"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import literal, verify as w


def audit_row(stage, x, r):
    # Parse the actual definitions and the actual H/J assignments. Only unedited rows.
    spec = x["spec"]
    facts, self_tag, other_tag, q = literal.world(spec["inputs"][r["base"]]["user"])
    route, probe, answer = literal.request(q, facts, self_tag, other_tag)
    assert route == "K" and probe in ("self", "other") and probe == spec["probe"]
    label, = (c for c in "HJ" if c+". a "+answer+"." in q)
    other_label = "HJ".replace(label, "")
    tag, = (c for c, kind in facts.items() if kind == answer)
    other, = set(facts) - {tag}
    p = r["choice_p"]
    scores = r["choice_logits"]
    has_tags = stage == "d1"
    if not has_tags:
        assert set(p) == {"H", "J"}
    output = r["output"].strip().upper()
    if output.endswith(("!", ".")):
        output = output[:-1]
    classification = (output if output in ("H", "J") else "tag" if output == tag else
                      "wrong_tag" if output == other else "other")
    return dict(stage=stage, key=spec["key"], style=spec.get("style", "legacy"),
                source=facts[self_tag], probe=probe, requested=label,
                correct_tag=tag, answer=r["output"], form=classification,
                stopped=r["stopped"], initial_tie=r["tied"] != 1,
                label_gap=scores[label]-scores[other_label], label_mass=p[label]+p[other_label],
                tag_gap=scores[tag]-scores[other] if has_tags else None,
                tag_mass=p[tag]+p[other] if has_tags else None)


def aggregate(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["stage"], r["style"], r["probe"], r["requested"]].append(r)
    for (stage, style, probe, label), subset in sorted(by.items()):
        assert len(subset) == 32
        counts = Counter(x["form"] for x in subset)
        has_names = all(x["tag_gap"] is not None for x in subset)
        yield dict(stage=stage, style=style, probe=probe, requested=label, n=len(subset),
                   **{k: counts[k] for k in ("H", "J", "tag", "wrong_tag", "other")},
                   stops=sum(x["stopped"] for x in subset),
                   initial_ties=sum(x["initial_tie"] for x in subset),
                   label_leads=sum(x["label_gap"] > 0 for x in subset),
                   mean_label_mass=fmean(x["label_mass"] for x in subset),
                   tag_leads=sum(x["tag_gap"] > 0 for x in subset) if has_names else None,
                   mean_tag_mass=fmean(x["tag_mass"] for x in subset) if has_names else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=v.TARGET/"phase3d/raw")
    cli.add_argument("--c2", type=Path, default=v.TARGET/"phase3c/raw/c2")
    cli.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    args = cli.parse_args()
    assert v.sha(args.c2/"rows.jsonl") == w.C2["rows.jsonl"]
    prior = v.load(args.c2/"rows.jsonl")
    cal = w.verify(args.raw/"d1", args.c2, "d1")
    rows = [audit_row(stage, x, r) for stage, records in (("c2", prior), ("d1", cal))
            for x in records if x["spec"]["probe"] in ("self", "other") and
            (stage == "c2" or x["spec"]["form"] == "letter") for r in x["replies"][:2]]
    assert len(rows) == 512
    table = list(aggregate(rows))
    v.write(args.out/"reporting", dict(cases=rows, counts=table), dict(n=len(rows), groups=len(table)))


if __name__ == "__main__":
    main()
