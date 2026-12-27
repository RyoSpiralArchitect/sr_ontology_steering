"""Run the fixed P3A-S silent panel using the original 8B inference path."""
import argparse
import json
import os
from pathlib import Path
import platform
import time

import phase3a_probe as run
from experiments.phase3a.silent import design as d


SOURCES = (*run.SOURCES, "phase3a_silent_probe.py", "experiments/phase3a/silent/design.py",
           "experiments/phase3a/silent/PLAN.md", "experiments/phase3a/score.py",
           "experiments/phase3a/noun/design.py")


def design(tok):
    rows = []
    for group in d.batches():
        for r in group:
            text = run.sep.render(r["user"], d.p.FRAMES[r["frame"]])
            if r["frame"]=="native":
                assert text == tok.apply_chat_template([dict(role="user",content=r["user"])],
                          tokenize=False,add_generation_prompt=True)
            ids = tok.encode(text,add_special_tokens=False)
            assert tok.decode(ids,skip_special_tokens=False)==text
            rows.append(dict(**r,text=text,input_ids=ids))
    print("noun, polarity, separator contrasts and I anchors",d.check(rows),flush=True)
    return {r["key"]:r for r in rows}


def collect(model,tok,schedule,path,stops):
    # Never reuse, append to or overwrite a prior run directory.
    with path.open("x") as out:
        for i,group in enumerate(schedule,1):
            start = time.monotonic()
            results = run.generate(model,tok,group,"cpu",stops)
            for r in results:
                assert r["left_pad"]==0 and tok.decode(r["output_ids"],skip_special_tokens=True)==r["output"]
                print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=out)
            out.flush()
            os.fsync(out.fileno())
            print(path.stem,i,"/",len(schedule),group[0]["key"],
                  [len(r["output_ids"]) for r in results],round(time.monotonic()-start,2),"s",flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--design-only",action="store_true")
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    tok = run.AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    by_key = design(tok)
    if args.design_only:
        return
    if args.out is None:
        cli.error("--out required for generation")
    args.out.mkdir(parents=True,exist_ok=False)
    torch = run.torch
    model = run.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="sdpa", device_map={"":"cpu"},
        local_files_only=True).eval()
    stops = sorted({tok.eos_token_id,tok.convert_tokens_to_ids("<|eot_id|>"),
                    tok.convert_tokens_to_ids("<|end_of_text|>")})
    assert stops==[128001,128009] and model.num_parameters()==8030261248
    meta = dict(model=args.model.name, torch=torch.__version__, transformers=run.transformers.__version__,
                python=platform.python_version(), device="cpu", threads=torch.get_num_threads(),
                machine=platform.machine(), stops=stops, label_ids={k:run.labels(tok,k) for k in ("C","I")},
                script_hashes={f:run.sep.sha(run.ROOT/f) for f in SOURCES},
                model_hashes={f:run.sep.sha(args.model/f) for f in ("config.json","tokenizer.json",
                              "tokenizer_config.json","model.safetensors.index.json")},
                dtype=str(model.dtype), attention=model.config._attn_implementation,
                params=model.num_parameters())
    (args.out/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    groups = [[by_key[r["key"]] for r in g] for g in d.batches()]
    collect(model,tok,groups,args.out/"rows.jsonl",stops)
    collect(model,tok,[[by_key[k]] for k in d.scalar_keys()],args.out/"scalar.jsonl",stops)


if __name__=="__main__":
    main()
