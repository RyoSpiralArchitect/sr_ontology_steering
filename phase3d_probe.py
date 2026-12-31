"""Run Phase 3D only after verifying the unedited measurement and archived C2 fit."""
import argparse
from pathlib import Path
import tempfile

from experiments.phase3c import audit as v, engine as e, steering as c
from experiments.phase3d import arms as a, design as d, intervene as patch, measure, runtime as r, verify as w


def before_inference(raw, c2, selection, decision):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        _, _, detail = measure.measure(raw, c2, path, confirm=True)
        assert selection.read_bytes() == (path/"selection.json").read_bytes()
        assert decision.read_bytes() == (path/"decision.json").read_bytes()
        if not detail["decision"]["proceed"]:
            raise RuntimeError("The unedited D2 panel does not support D3")
        return detail["chosen"]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--c2", type=Path, required=True)
    cli.add_argument("--raw", type=Path, required=True, help="contains d1 and d2 folders")
    cli.add_argument("--selection", type=Path, required=True)
    cli.add_argument("--decision", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--design-only", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    chosen = before_inference(args.raw, args.c2, args.selection, args.decision)
    tok = e.tokenizer(args.model)
    specs = d.schedule(chosen, e.encoder(tok), a.ARMS)
    r.check_tokens(tok, specs)
    bank, tail = patch.load_fit(args.c2)
    assert all(x["input_ids"][s["start"]+1:s["end"]] == tail for s in specs for x in s["inputs"])
    batches = [[s] for s in specs]
    count = len(batches)*len(a.ARMS)*2
    assert count == 48640
    print("intervene", count, "replies", len(batches), "batches", r.fingerprint(batches), flush=True)
    if args.design_only:
        return
    if not args.out:
        cli.error("--out is required for inference")
    net = e.load(args.model)
    info = e.meta(args.model, tok, net, "intervene", (*r.SOURCES, *sorted(w.EXTRA)))
    r.verify_base(info, args.c2/"meta.json")
    info.update(origin=v.sha(args.c2/"meta.json"), inputs_sha=r.fingerprint(batches),
                selection_sha=v.sha(args.selection), decision_sha=v.sha(args.decision),
                chosen=chosen, count=count, batches=len(batches), arms=list(a.ARMS),
                numpy=c.np.__version__, fit_sha={p: v.sha(args.c2/p) for p in ("fit.json", "deltas.npy")},
                vectors={k: e.digest(t) for k, t in bank.items()})
    e.initialize(args.out, info, args.resume)
    r.launch(args.out/"batches.jsonl", batches,
             lambda x: r.generate(net, tok, x, patch.Intervention(x[0], bank)), args.resume)


if __name__ == "__main__":
    main()
