"""Separate matched-format D4 follow-up, after completion of D3."""
import argparse
from pathlib import Path

from experiments.phase3c import audit as v, engine as e
from experiments.phase3d import runtime as r, verify as w
from experiments.phase3d.compact import masks as m, intervene as patch
from phase3d_probe import before_inference


def source(raw, stage):
    reference = raw/("d2x" if stage == "d4a" else "d2")
    records = [rec for batch in v.load(reference/"batches.jsonl") for rec in batch["records"]]
    return m.original(records, records, stage)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=list(m.ARMS), required=True)
    for k in ("model", "raw", "c2", "selection", "decision"):
        cli.add_argument("--"+k, type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--design-only", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    stage = args.stage
    chosen = before_inference(args.raw, args.c2, args.selection, args.decision)
    tok = e.tokenizer(args.model)
    batches = m.schedule(chosen, e.encoder(tok), stage)
    r.check_tokens(tok, [x[0] for x in batches])
    count = len(batches)*2*len(m.ARMS[stage])
    previous = source(args.raw, stage)
    for s, in batches:
        assert previous[s["key"]]["spec"] | dict(arms=s["arms"]) == s
    print(stage, count, "replies", len(batches), "batches", r.fingerprint(batches), flush=True)
    if args.design_only:
        return
    if not args.out:
        cli.error("--out is required for inference")
    references = {}
    for prior in (("d2x", "d3") if stage == "d4a" else ("d2x", "d3", "d4a")):
        path = args.raw/prior
        info = v.read(path/"meta.json")
        assert info["selection_sha"] == v.sha(args.selection)
        with (path/"batches.jsonl").open(encoding="utf-8") as f:
            assert sum(1 for _ in f) == info["batches"] == {"d2x": 32, "d3": 608, "d4a": 64}[prior]
        references[prior] = w.archive(path)
    net = e.load(args.model)
    info = e.meta(args.model, tok, net, stage, (*r.SOURCES, *sorted(w.EXTRA), *m.SCRIPT))
    r.verify_base(info, args.c2/"meta.json")
    info.update(origin=v.sha(args.c2/"meta.json"), inputs_sha=r.fingerprint(batches),
                selection_sha=v.sha(args.selection), decision_sha=v.sha(args.decision),
                chosen=chosen, count=count, batches=len(batches), arms=list(m.ARMS[stage]),
                references=references)
    e.initialize(args.out, info, args.resume)
    r.launch(args.out/"batches.jsonl", batches,
             lambda x: r.generate(net, tok, x, patch.Clamp(x[0])), args.resume)


if __name__ == "__main__":
    main()
