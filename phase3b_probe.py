"""Generate one independent phase of P3B using the P3A Llama CPU path."""
import argparse
import json
import os
from pathlib import Path
import platform
import time

import phase3a_probe as run
from experiments.phase3b import design as d


SOURCES = (*run.SOURCES, "experiments/phase3a/noun/design.py",
           "experiments/phase3a/score.py","experiments/phase3a/silent/design.py",
           "experiments/phase3b/PLAN.md","experiments/phase3b/design.py",
           "experiments/phase3b/RUBRIC.md","phase3b_probe.py")


def design(tok,phase):
    rows = []
    for group in d.batches(phase):
        for r in group:
            text = run.sep.render(r["user"],d.a.FRAMES[r["frame"]])
            if r["frame"]=="native":
                assert text==tok.apply_chat_template([dict(role="user",content=r["user"])],
                          tokenize=False,add_generation_prompt=True)
            ids = tok.encode(text,add_special_tokens=False)
            assert tok.decode(ids,skip_special_tokens=False)==text
            rows.append(dict(**r,text=text,input_ids=ids))
    print(phase,len(rows),d.check(rows,phase),flush=True)
    return {r["key"]:r for r in rows}


def collect(model,tok,schedule,path,stops,resume):
    # Reuse completed batches only when their schedule and metadata agree.
    seen = []
    if resume and path.exists():
        seen = [json.loads(line) for line in path.read_text().splitlines()]
    expected = [r for g in schedule for r in g]
    assert len(seen)<=len(expected)
    for r,ref in zip(seen,expected):
        assert all(r[k]==v for k,v in ref.items())
    by_key = {r["key"]: r for r in seen}
    assert len(seen)==len(by_key)
    with path.open("a" if resume else "x") as out:
        for i,group in enumerate(schedule,1):
            if all(x["key"] in by_key for x in group):
                continue
            start = time.monotonic()
            results = run.generate(model,tok,group,"cpu",stops)
            for r in results:
                assert tok.decode(r["output_ids"],skip_special_tokens=True)==r["output"]
                if r["key"] in by_key:
                    assert r==by_key[r["key"]]
                else:
                    print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=out)
            out.flush()
            os.fsync(out.fileno())
            print(path.stem,i,"/",len(schedule),group[0]["key"],
                  "seconds",round(time.monotonic()-start,2),flush=True)
    assert len(path.read_text().splitlines())==len(expected)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase",choices=list(d.PROBES))
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--design-only",action="store_true")
    cli.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    tok=run.AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    if args.design_only:
        for part in d.PROBES:
            design(tok,part)
        return
    if not args.phase or not args.out:
        cli.error("--phase and --out are required for inference")
    phase=args.phase
    by=design(tok,phase)
    args.out.mkdir(parents=True,exist_ok=args.resume)
    torch=run.torch
    model=run.AutoModelForCausalLM.from_pretrained(
        args.model,dtype=torch.float16,attn_implementation="sdpa",device_map={"":"cpu"},
        local_files_only=True).eval()
    stops=sorted({tok.eos_token_id,tok.convert_tokens_to_ids("<|eot_id|>"),
                  tok.convert_tokens_to_ids("<|end_of_text|>")})
    assert stops==[128001,128009] and model.num_parameters()==8030261248
    meta=dict(phase=phase,model=args.model.name,torch=torch.__version__,transformers=run.transformers.__version__,
              python=platform.python_version(),device="cpu",threads=torch.get_num_threads(),
              machine=platform.machine(),stops=stops,label_ids={k:run.labels(tok,k) for k in ("C","I")},
              script_hashes={f:run.sep.sha(run.ROOT/f) for f in SOURCES},
              model_hashes={f:run.sep.sha(args.model/f) for f in ("config.json","tokenizer.json",
                           "tokenizer_config.json","model.safetensors.index.json")},
              dtype=str(model.dtype),attention=model.config._attn_implementation,params=model.num_parameters())
    meta_path=args.out/"meta.json"
    if meta_path.exists():
        assert json.loads(meta_path.read_text())==meta
    else:
        meta_path.write_text(json.dumps(meta,indent=2)+"\n")
    groups=[[by[r["key"]] for r in g] for g in d.batches(phase)]
    collect(model,tok,groups,args.out/"rows.jsonl",stops,args.resume)
    collect(model,tok,[[by[k]] for k in d.repeats(phase)],args.out/"scalar.jsonl",stops,args.resume)


if __name__=="__main__":
    main()
