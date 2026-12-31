"""Unedited calibration and held-out verification for Phase 3D."""
import argparse
import json
from pathlib import Path

from experiments.phase3c import engine as e
from experiments.phase3d import design as d, runtime as r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--origin", type=Path, required=True, help="frozen C2 meta.json")
    parser.add_argument("--selection", type=Path, help="D1 decision file, only for D2")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--design-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    tok = e.tokenizer(args.model)
    chosen = json.loads(args.selection.read_text())["chosen"] if args.selection else None
    stage = "confirm" if chosen is not None else "calibrate"
    specs = d.schedule(chosen, e.encoder(tok))
    r.check_tokens(tok, specs)
    batches = d.pack(specs)
    print(stage, len(specs)*2, "replies", len(batches), "batches", r.fingerprint(batches), flush=True)
    if args.design_only:
        return
    if not args.out:
        parser.error("--out required for inference")
    net = e.load(args.model)
    info = e.meta(args.model, tok, net, stage, r.SOURCES)
    r.verify_base(info, args.origin)
    info.update(origin=e.runtime.sep.sha(args.origin), inputs_sha=r.fingerprint(batches),
                selection_sha=e.runtime.sep.sha(args.selection) if args.selection else None,
                chosen=chosen, count=len(specs)*2, batches=len(batches))
    e.initialize(args.out, info, args.resume)
    r.launch(args.out/"batches.jsonl", batches, lambda x: r.generate(net, tok, x), args.resume)


if __name__ == "__main__":
    main()
