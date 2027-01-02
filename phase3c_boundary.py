"""C1 paired prefill interventions. Run from the repository root."""
import argparse
from pathlib import Path
from experiments.phase3c import engine as e, boundary as b


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--design-only", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    tok = e.tokenizer(args.model)
    schedule = list(b.schedule(e.encoder(tok)))
    print("C1", len(schedule), "batches", len(schedule)*10, "decodes", flush=True)
    if args.design_only:
        return
    if not args.out:
        cli.error("--out is required")
    model = e.load(args.model)
    meta = e.meta(args.model, tok, model, "boundary",
                  ["phase3c_boundary.py", "experiments/phase3c/boundary.py"])
    e.initialize(args.out, meta, args.resume)
    e.records(args.out/"rows.jsonl", schedule,
              lambda spec: e.generate(model, tok, spec, b.Boundary(spec)), args.resume)


if __name__ == "__main__":
    main()
