"""C3. Localize the fish's bubble token in the local 8B checkpoint."""
import argparse
import json
from pathlib import Path
from experiments.phase3c import engine as e
from experiments.phase3c.bubbles import design as d, runtime as r

EXTRA = ["phase3c_bubbles.py", "experiments/phase3c/boundary.py"]+[
    "experiments/phase3c/bubbles/"+name for name in
    ("PLAN.md", "design.py", "interventions.py", "runtime.py")]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--design-only", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    tok = e.tokenizer(args.model)
    stages = d.schedules(r.encoder(tok))
    print("C3", d.STAGES, flush=True)
    if args.design_only:
        return
    if not args.out:
        cli.error("--out is required")
    model = e.load(args.model)
    assert model.config.num_attention_heads == 32 and model.config.num_key_value_heads == 8
    assert model.model.layers[0].self_attn.head_dim == 128
    meta = e.meta(args.model, tok, model, "bubbles", EXTRA)
    meta.update(bubble_labels=d.LABELS)
    e.initialize(args.out, meta, args.resume)
    scan = r.records(args.out/"scan.jsonl", stages["scan"], r.Sweep(model), args.resume)
    window = r.records(args.out/"window.jsonl", stages["window"],
                       lambda s: r.run(model, tok, s, None), args.resume)
    chosen = dict(selection=d.select(scan, window),
                  hashes={k: e.runtime.sep.sha(args.out/(k+".jsonl")) for k in ("scan", "window")})
    path = args.out/"selection.json"
    if path.exists():
        assert args.resume and json.loads(path.read_text()) == chosen
    else:
        with path.open("x") as f:
            print(json.dumps(chosen, indent=2), file=f)
    print("sealed", path.name, e.runtime.sep.sha(path), chosen["selection"], flush=True)
    for name in ("transfer", "read", "story", "payload"):
        r.records(args.out/(name+".jsonl"), stages[name],
                  lambda s: r.run(model, tok, s, chosen["selection"]), args.resume)


if __name__ == "__main__":
    main()
