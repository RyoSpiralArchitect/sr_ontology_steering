"""Follow-up measurement checks. Run offline on Furnace with local checkpoints."""
import argparse
import json
import os
import time
from pathlib import Path

import phase3a_probe as main
from experiments.phase3a.checks import design as d


SOURCES = (*main.SOURCES,"phase3a_checks.py","experiments/phase3a/checks/design.py",
           "experiments/phase3a/checks/PLAN.md","experiments/phase3a/score.py")


def design(mode,original,tok):
    rows = []
    groups = []
    for group in d.schedule(mode):
        batch = []
        for r in group:
            txt = main.sep.render(r["user"],d.p.FRAMES[r["frame"]])
            ids = tok.encode(txt,add_special_tokens=False)
            assert tok.decode(ids,skip_special_tokens=False)==txt
            if mode=="reference" or r["frame"]=="native":
                assert txt==tok.apply_chat_template([dict(role="user",content=r["user"])],
                           tokenize=False,add_generation_prompt=True,date_string=d.p.FRAMES[r["frame"]])
            batch.append(dict(**r,text=txt,input_ids=ids))
        if mode=="reference":
            batch.sort(key=lambda x: -len(x["input_ids"]))
        rows.extend(batch)
        groups.append(batch)
    d.validate(rows,mode,original)
    print(mode,len(rows),"prompts",len(groups),"batches verified",flush=True)
    return groups


def run(args,model,tok,mode,groups):
    dst = args.out/mode
    dst.mkdir(parents=True,exist_ok=args.resume)
    count = 3212749824 if mode=="reference" else 8030261248
    assert model.num_parameters()==count
    stops = sorted({tok.eos_token_id,tok.convert_tokens_to_ids("<|eot_id|>"),
                    tok.convert_tokens_to_ids("<|end_of_text|>")})
    assert stops==[128001,128009]
    meta = dict(model=args.model.name,params=count,device="cpu",dtype=str(model.dtype),
        attention=model.config._attn_implementation,mode=mode,torch=main.torch.__version__,
        threads=main.torch.get_num_threads(),transformers=main.transformers.__version__,
        stops=stops, label_ids={k:main.labels(tok,k) for k in ("C","I")},
        original_hash=main.sep.sha(args.p3a/"rows.jsonl"),
        script_hashes={k:main.sep.sha(main.ROOT/k) for k in SOURCES},
        model_hashes={f:main.sep.sha(args.model/f) for f in ("config.json","tokenizer.json",
                      "tokenizer_config.json","model.safetensors.index.json")})
    metadata=dst/"meta.json"
    if metadata.exists():
        assert json.loads(metadata.read_text())==meta
    else:
        metadata.write_text(json.dumps(meta,indent=2)+"\n")
    path=dst/"rows.jsonl"
    saved = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line)
            assert r["key"] not in saved
            saved[r["key"]]=r
    with path.open("a") as out:
        for i,group in enumerate(groups,1):
            if all(r["key"] in saved for r in group):
                continue
            start=time.monotonic()
            answers=main.generate(model,tok,group,"cpu",stops)
            for r in answers:
                assert tok.decode(r["output_ids"],skip_special_tokens=True)==r["output"]
                if r["key"] in saved:
                    assert saved[r["key"]]==r
                else:
                    print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=out)
            out.flush()
            os.fsync(out.fileno())
            print(mode,i,"/",len(groups),group[0]["key"],[len(r["output_ids"]) for r in answers],
                  round(time.monotonic()-start,2),"s",flush=True)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--p3a",type=Path,required=True)
    parser.add_argument("--panel",choices=["8b","3b"],required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--design-only",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    original={r["key"]:r for r in map(json.loads,(args.p3a/"rows.jsonl").read_text().splitlines())}
    assert len(original)==660
    tok=main.AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    modes=["ties","labels"] if args.panel=="8b" else ["reference"]
    schedules={mode:design(mode,original,tok) for mode in modes}
    if args.design_only:
        return
    if not args.out:
        parser.error("--out required for inference")
    model=main.AutoModelForCausalLM.from_pretrained(args.model,dtype=main.torch.float16,
              attn_implementation="sdpa",device_map={"":"cpu"},local_files_only=True).eval()
    for mode in modes:
        run(args,model,tok,mode,schedules[mode])


if __name__=="__main__":
    cli()
