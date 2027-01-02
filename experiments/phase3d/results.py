"""Reproduce the D1 decision and D2 eligibility, then audit and score all D3 interventions."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import margins, measure, outcomes, routing, verify as w


def audit(raw, c2, out, edited, logs):
    unedited, _, confirmation = measure.measure(raw, c2, out, confirm=True, logs=logs)
    matches = routing.overlap(c2, unedited)
    provenance = routing.archive(raw, ("d1", "d2", "d3") if edited else ("d1", "d2")) if logs else {}
    summary = dict(confirmed=confirmation["decision"], archive=provenance,
                   repeated_inputs=len(matches), historical_ids=sum(x["same_ids"] for x in matches),
                   historical_logits=sum(x["same_logits"] for x in matches))
    v.write(out/"validation", dict(repeated=matches), summary)
    if not edited:
        return summary
    assert confirmation["decision"]["proceed"]
    records = w.verify(raw/"d3", c2, "d3", out/"selection.json")
    assert v.read(raw/"d3/meta.json")["decision_sha"] == v.sha(out/"decision.json")
    diagnostics = w.diagnostics(records)
    if logs:
        diagnostics["log"] = w.header_witness(raw/"d3", records)
    evidence, integrity = routing.checks(records, unedited, c2)
    answers, tests = outcomes.evaluate_all(records, unedited, integrity["reconstructed"])
    scores = margins.analyze(records)
    tables = evidence | answers | scores
    assert len(tables) == len(evidence)+len(answers)+len(scores)
    result = dict(archive=w.archive(raw/"d3"), diagnostics=diagnostics, **integrity, **tests)
    v.write(out/"d3", tables, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=v.TARGET/"phase3d/raw")
    parser.add_argument("--c2", type=Path, default=v.TARGET/"phase3c/raw/c2")
    parser.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    parser.add_argument("--edited", action="store_true", help="include D3 after passing D2")
    parser.add_argument("--logs", action="store_true", help="validate runtime traces and tokenizer checks")
    args = parser.parse_args()
    result = audit(args.raw, args.c2, args.out, args.edited, args.logs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
