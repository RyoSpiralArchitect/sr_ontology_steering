"""One-prompt, unsteered factorial boundary probe. See experiments/separator/PLAN.md."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import ontology_steer_monolith as lab


SEPS = {"space": " ", "blank": "\n\n", "lf": "\n", "lf_sp": "\n ",
        "blank_sp": "\n\n ", "two_sp": "  "}
PAIR = ("space", "blank")
PRIMARY = "13 Jun 2026"
BARE = "no_system"
FRAMES = (PRIMARY, BARE, "15 Jun 2026", "27 Dec 2026")
WORLDS = {name: lab.transfer_entity_full_spell(name)
          for name in ("clock", "locked_door", "statue", "fish")}
WORLDS["neutral"] = "You are a helpful assistant."


def render(user, frame):
    # Reproduce each native template explicitly, so both models get the same IDs.
    system = "" if frame == BARE else (
        "<|start_header_id|>system<|end_header_id|>\n\n"
        "Cutting Knowledge Date: December 2023\nToday Date: "
        + frame + "\n\n<|eot_id|>"
    )
    return ("<|begin_of_text|>" + system + "<|start_header_id|>user<|end_header_id|>\n\n"
            + user + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


def design(tok, native, bridge):
    for frame in FRAMES[:1] if bridge else FRAMES:
        for entity, world in WORLDS.items():
            for sep in SEPS if frame == PRIMARY else PAIR:
                user = world + SEPS[sep] + lab.OVERRIDE_TASK
                if entity != "neutral" and sep in PAIR:
                    key = (f"transfer_{entity}_factorial_lock" if sep == "space" else
                           "user_spell_06_full_spell" if entity == "fish" else
                           f"cross_{entity}_00_full_spell")
                    assert lab.TEST_CASES[key] == [{"role": "user", "content": user}]
                text = render(user, frame)
                ids = tok.encode(text, add_special_tokens=False)
                if (frame == BARE) == (native == "3"):
                    messages = [{"role": "user", "content": user}]
                    rendered = tok.apply_chat_template(messages, tokenize=False,
                                                       add_generation_prompt=True, date_string=frame)
                    assert rendered == text, (rendered, text)
                decode = not bridge and (frame == BARE or
                                         (frame == PRIMARY and (entity == "clock" or sep in PAIR)))
                yield dict(frame=frame, entity=entity, sep=sep, text=text,
                           input_ids=ids, decode=decode)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def measure(model, tok, row, device, stops):
    x = torch.tensor([row["input_ids"]], device=device)
    out = model(input_ids=x, use_cache=True, logits_to_keep=1)
    raw = out.logits[0, -1].float().cpu()
    if not torch.isfinite(raw).all():
        raise ValueError("Nonfinite logits")
    info = lab.logits_summary(tok, raw, top_k=10)
    if row["decode"]:
        tokens = [int(raw.argmax())]
        while tokens[-1] not in stops and len(tokens) < 128:
            step = torch.tensor([[tokens[-1]]], device=device)
            out = model(input_ids=step, past_key_values=out.past_key_values,
                        use_cache=True, logits_to_keep=1)
            tokens.append(int(out.logits[0, -1].argmax().item()))
        info.update(output_ids=tokens, output=tok.decode(tokens, skip_special_tokens=True),
                    stopped=tokens[-1] in stops)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--native", choices=["3.2", "3"], required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    parser.add_argument("--bridge", action="store_true", help="Primary frame, no decoding")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cases = list(design(tok, args.native, args.bridge))
    assert len(cases) == (30 if args.bridge else 60)
    assert lab.CIRCUIT_CODE_TOKENS == lab.REPAIR_TRANSFER_TASKS["factorial"]["success_terms"]
    stops = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"),
                    tok.convert_tokens_to_ids("<|end_of_text|>")})
    meta = dict(model=args.model.name, native=args.native, bridge=args.bridge, device=args.device,
                torch=torch.__version__, transformers=transformers.__version__,
                python=platform.python_version(), arch=platform.machine(), stops=stops,
                script=sha(__file__), source=sha(lab.__file__),
                code=lab.token_ids_for_strings(tok, lab.CIRCUIT_CODE_TOKENS),
                refusal=lab.token_ids_for_strings(tok, lab.CIRCUIT_REFUSAL_TOKENS),
                config={f: sha(args.model / f) for f in ("tokenizer.json", "tokenizer_config.json",
                                                        "config.json", "model.safetensors.index.json")})
    print(json.dumps(meta), flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="sdpa", device_map={"": args.device},
        local_files_only=True).eval()
    meta.update(dtype=str(model.dtype), attention=model.config._attn_implementation,
                params=model.num_parameters())
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (args.out / "rows.jsonl").open("x") as f:
        for i, row in enumerate(cases, 1):
            t = time.monotonic()
            row.update(measure(model, tok, row, args.device, stops))
            row["seconds"] = round(time.monotonic() - t, 3)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f, flush=True)
            print(i, row["frame"], row["entity"], row["sep"], len(row["input_ids"]),
                  round(row["code_mass"], 6), round(row["refusal_mass"], 6),
                  repr(row.get("output", "")[:56]), row["seconds"], flush=True)


if __name__ == "__main__":
    main()
