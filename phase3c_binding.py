"""C2 role assignment steering. Requires a local Llama 3 8B Instruct."""
import argparse
from pathlib import Path

from experiments.phase3c import binding as b, engine as e, steering as s


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--design-only", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    tok = e.tokenizer(args.model)
    fit, test = b.design(s.encoder(tok))
    assert tok.decode(fit[0]["tail"]) == b.TAIL
    for table in b.LABELS.values():
        for label, token in table.items():
            assert tok.encode(label, add_special_tokens=False) == [token]
    print("C2", 2*len(fit), "untasked prefixes", len(fit[0]["tail"])+1, "sites",
          len(test), "batches", len(test)*len(b.ARMS)*2, "decodes", flush=True)
    if args.design_only:
        return
    if not args.out:
        cli.error("--out is required")
    model = e.load(args.model)
    meta = e.meta(args.model, tok, model, "binding",
                  ["phase3c_binding.py", "experiments/phase3c/binding.py",
                   "experiments/phase3c/steering.py", "experiments/phase3c/TRANSFER.md"])
    meta.update(binding_labels=b.LABELS, seeds=b.SEEDS, numpy=s.np.__version__)
    e.initialize(args.out, meta, args.resume)
    bank = s.estimate(args.out, model, tok, fit, args.resume)
    e.records(args.out/"rows.jsonl", test,
              lambda spec: e.generate(model, tok, spec, s.Steering(spec, bank),
                                      labels=b.LABELS[spec["kind"]]), args.resume)


if __name__ == "__main__":
    main()
