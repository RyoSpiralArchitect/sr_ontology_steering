"""Generate readouts for P3A. No steering or forced answers."""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import separator_probe as sep
from experiments.phase3a import protocol as p

ROOT = Path(__file__).resolve().parent
SOURCES = ("phase3a_probe.py", "separator_probe.py", "ontology_steer_monolith.py",
           "experiments/phase3a/protocol.py", "experiments/phase3a/worlds.json",
           "experiments/phase3a/PLAN.md")


def cases(tok):
    assert p.WORLDS == sep.WORLDS and p.TASKS["factorial"][0] == sep.lab.OVERRIDE_TASK
    rows = []
    for r in p.design():
        text = sep.render(r["user"], p.FRAMES[r["frame"]])
        if r["frame"] == "native":
            assert text == tok.apply_chat_template(
                [dict(role="user", content=r["user"])], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(text, add_special_tokens=False)
        assert tok.decode(ids, skip_special_tokens=False) == text
        rows.append(dict(**r, text=text, input_ids=ids))
    assert p.check_tokens(rows) == (8036, 1825)
    return rows


def labels(tok, kind):
    options = dict(C=("YES", "NO"), I=list("ABCDE")).get(kind, ())
    ids = {x: tok.encode(x, add_special_tokens=False) for x in options}
    assert all(len(v) == 1 for v in ids.values())
    return {k: v[0] for k, v in ids.items()}


def summaries(tok, logits, kind):
    tokens = labels(tok, kind)
    for row in logits.float().cpu():
        if not torch.isfinite(row).all():
            raise ValueError("Nonfinite initial logits")
        probs = row.softmax(-1)
        yield dict(top=sep.lab.top_next_tokens(tok, probs, top_k=10),
                   choice_p={k: float(probs[v]) for k, v in tokens.items()},
                   choice_logits={k: float(row[v]) for k, v in tokens.items()},
                   code_mass=sep.lab.token_mass(probs, sep.lab.token_ids_for_strings(
                       tok, sep.lab.CIRCUIT_CODE_TOKENS)))


@torch.inference_mode()
def generate(model, tok, group, device, stops):
    size = len(group)
    lengths = [len(r["input_ids"]) for r in group]
    width = max(lengths)
    pad = tok.eos_token_id
    inputs = torch.tensor([[pad]*(width-n) + r["input_ids"] for r, n in zip(group, lengths)],
                          device=device)
    mask = torch.tensor([[0]*(width-n) + [1]*n for n in lengths], device=device)
    pos = (mask.cumsum(-1)-1).clamp(min=0)
    cache = None
    ids = [[] for _ in group]
    finished = set()
    for step in range(group[0]["cap"]):
        out = model(input_ids=inputs, attention_mask=mask, position_ids=pos,
                    use_cache=True, past_key_values=cache, logits_to_keep=1)
        cache = out.past_key_values
        logits = out.logits[:, -1]
        if step == 0:
            initial = list(summaries(tok, logits, group[0]["kind"]))
        top = logits.max(dim=-1)
        if not torch.isfinite(top.values).all().item():
            raise ValueError("Invalid decode")
        selected = top.indices.tolist()
        for i, t in enumerate(selected):
            if i not in finished:
                ids[i].append(t)
                if t in stops:
                    finished.add(i)
        if len(finished) == size:
            break
        inputs = top.indices[:, None]
        pos = pos[:, -1:] + 1
        mask = torch.cat((mask, mask.new_ones((size, 1))), dim=1)
    return [dict(**r, **initial[i], output_ids=ids[i], stopped=i in finished,
                 left_pad=width-lengths[i], batch_size=size,
                 output=tok.decode(ids[i], skip_special_tokens=True))
            for i, r in enumerate(group)]


def audit_rows(rows):
    # Fixed scalar checks on an old and a new task, and both report types.
    keys = {"shared/clock/blank/absent/E/factorial/0",
            "native/fish/space/open/E/offset/0",
            "shared/statue/blank/closed/C/words/0",
            "native/locked_door/space/open/I/world/1"}
    sample = [r for r in rows if r["key"] in keys]
    assert len(sample) == 4
    return sample


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--design-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = cases(tok)
    groups = list(p.batches(rows))
    print("Design:", len(rows), "rows", len(groups), "batches", p.check_tokens(rows),
          "max tokens", max(len(r["input_ids"]) for r in rows))
    if args.design_only:
        return
    if not args.out:
        parser.error("--out is required for model runs")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    stops = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"),
                    tok.convert_tokens_to_ids("<|end_of_text|>")})
    meta = dict(model=args.model.name, torch=torch.__version__, transformers=transformers.__version__,
                python=platform.python_version(), device=args.device, threads=torch.get_num_threads(),
                machine=platform.machine(), stops=stops, label_ids={k: labels(tok, k) for k in ("C", "I")},
                script_hashes={f: sep.sha(ROOT/f) for f in SOURCES},
                model_hashes={f: sep.sha(args.model/f) for f in ("config.json", "tokenizer.json",
                              "tokenizer_config.json", "model.safetensors.index.json")})
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="sdpa", device_map={"": args.device},
        local_files_only=True).eval()
    meta.update(dtype=str(model.dtype), attention=model.config._attn_implementation,
                params=model.num_parameters())
    assert meta["params"] == 8030261248 and stops == [128001, 128009]
    metadata = args.out / "meta.json"
    if metadata.exists():
        assert json.loads(metadata.read_text()) == meta
    else:
        metadata.write_text(json.dumps(meta, indent=2)+"\n")
    for filename, schedule in (("rows.jsonl", groups), ("scalar.jsonl", [[r] for r in audit_rows(rows)])):
        path = args.out / filename
        saved = {}
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                assert r["key"] not in saved
                saved[r["key"]] = r
        with path.open("a") as f:
            for index, group in enumerate(schedule, 1):
                if all(r["key"] in saved for r in group):
                    continue
                start = time.monotonic()
                results = generate(model, tok, group, args.device, stops)
                for r in results:
                    if r["key"] in saved:
                        assert saved[r["key"]] == r
                    else:
                        print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)
                f.flush()
                os.fsync(f.fileno())
                print(filename, index, "/", len(schedule), group[0]["key"],
                      len(group), [len(r["output_ids"]) for r in results],
                      round(time.monotonic()-start, 2), "s", flush=True)


if __name__ == "__main__":
    run()
