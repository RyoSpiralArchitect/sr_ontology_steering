"""An independent no-hook test of the wording by format crossover in the D1 partner task."""
import argparse
from pathlib import Path

from experiments.phase3c import audit as v, engine as e
from experiments.phase3d import design as d, runtime as r


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--raw", type=Path, required=True)
    cli.add_argument("--origin", type=Path, required=True)
    cli.add_argument("--selection", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--design-only", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    tok = e.tokenizer(args.model)
    chosen = v.read(args.selection)["chosen"]
    assert chosen["K"] == "partner.free"
    tasks = []
    for form in ("free", "word"):
        full = d.schedule(chosen | dict(K="partner."+form), e.encoder(tok))
        tasks.extend(x for x in full if x["route"] == "K")
    assert len({x["key"] for x in tasks}) == len(tasks) == 256
    r.check_tokens(tok, tasks)
    batches = d.pack(tasks)
    print("crossover", len(tasks)*2, "replies", len(batches), "batches", r.fingerprint(batches), flush=True)
    if args.design_only:
        return
    if not args.out:
        cli.error("--out required for inference")
    meta = args.raw/"d2/meta.json"
    assert v.read(meta)["selection_sha"] == v.sha(args.selection)
    with (args.raw/"d2/batches.jsonl").open(encoding="utf-8") as file:
        assert sum(1 for _ in file) == v.read(meta)["batches"]
    net = e.load(args.model)
    extra = ("phase3d_crossover.py", "experiments/phase3d/CROSSOVER.md")
    info = e.meta(args.model, tok, net, "crossover", (*r.SOURCES, *extra))
    r.verify_base(info, args.origin)
    info.update(origin=v.sha(args.origin), inputs_sha=r.fingerprint(batches), based_on=v.sha(meta),
                selection_sha=v.sha(args.selection), chosen=chosen, count=512, batches=len(batches))
    e.initialize(args.out, info, args.resume)
    r.launch(args.out/"batches.jsonl", batches, lambda x: r.generate(net, tok, x), args.resume)


if __name__ == "__main__":
    main()
