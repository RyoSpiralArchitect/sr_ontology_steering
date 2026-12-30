"""Offline Llama 3 8B runtime for task-prefix interventions.

Hooks are installed for prefill only. Later tokens use the resulting cache.
Never run generated code or inject candidate answer tokens.
"""
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import phase3a_probe as runtime
from experiments.phase3a import protocol as a

torch = runtime.torch
ROOT = runtime.ROOT
lab = runtime.sep.lab
STOPS = [128001, 128009]
FILES = (*runtime.SOURCES, "experiments/phase3a/noun/design.py",
         "experiments/phase3a/score.py", "experiments/phase3a/silent/design.py",
         "experiments/phase3b/design.py", "experiments/phase3c/PLAN.md",
         "experiments/phase3c/engine.py")


def tokenizer(path):
    if not __debug__:
        raise RuntimeError("Run without -O")
    tok = runtime.AutoTokenizer.from_pretrained(path, local_files_only=True)
    assert sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"),
                   tok.convert_tokens_to_ids("<|end_of_text|>")}) == STOPS
    return tok


def encoder(tok):
    def make(frame, user):
        text = runtime.sep.render(user, a.FRAMES[frame])
        if frame == "native":
            assert text == tok.apply_chat_template([dict(role="user", content=user)],
                         tokenize=False, add_generation_prompt=True)
        ids = tok.encode(text, add_special_tokens=False)
        assert tok.decode(ids, skip_special_tokens=False) == text
        return text, ids
    return make


def load(path):
    model = runtime.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cpu"},
        local_files_only=True).eval()
    assert model.num_parameters() == 8030261248 and model.dtype == torch.float16
    assert model.config._attn_implementation == "sdpa" and torch.get_num_threads() == 12
    assert len(lab.get_decoder_layers(model)) == 32
    return model


def meta(path, tok, model, phase, extra):
    files = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json")
    return dict(phase=phase, model=path.name, torch=torch.__version__,
                transformers=runtime.transformers.__version__, python=platform.python_version(),
                device="cpu", threads=torch.get_num_threads(), machine=platform.machine(),
                stops=STOPS, label_ids={k: runtime.labels(tok, k) for k in ("C", "I")},
                script_hashes={p: runtime.sep.sha(ROOT/p) for p in (*FILES, *extra)},
                model_hashes={p: runtime.sep.sha(path/p) for p in files},
                dtype=str(model.dtype), attention=model.config._attn_implementation,
                params=model.num_parameters())


def initialize(out, metadata, resume):
    out.mkdir(parents=True, exist_ok=resume)
    p = out/"meta.json"
    if p.exists():
        assert resume and json.loads(p.read_text()) == metadata
    else:
        with p.open("x") as f:
            print(json.dumps(metadata, indent=2), file=f)


def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


@contextmanager
def install(layers, intervention):
    """The projected keys are pre-RoPE. Positions do not move in C1 or C2."""
    handles, seen = [], set()
    def change(index, side):
        def hook(module, inputs, out):
            assert out.ndim == 3 and out.size(-1) == 1024 and out.size(1) > 1
            assert out.dtype == torch.float16 and (index, side) not in seen
            seen.add((index, side))
            return intervention.edit(index, side, out)
        return hook
    try:
        for i, block in enumerate(layers):
            for side in ("k", "v"):
                layer = getattr(block.self_attn, side + "_proj")
                handles.append(layer.register_forward_hook(change(i, side)))
        yield
        assert seen == {(i, side) for i in range(len(layers)) for side in ("k", "v")}
    finally:
        for handle in handles:
            handle.remove()


def prepare(spec, tok, count):
    width = spec["width"]
    seq = [r["input_ids"] for r in spec["inputs"]]
    assert len(seq) == 2 and len(seq[0]) == len(seq[1]) <= width and count % 2 == 0
    pad = width - len(seq[0])
    x = torch.tensor([[tok.eos_token_id] * pad + s for s in seq] * (count // 2))
    mask = torch.tensor([[0] * pad + [1] * (width-pad)] * count)
    return x, mask, (mask.cumsum(-1)-1).clamp(min=0)


def summary(logits, tok, labels):
    # Store a complete first-logit digest, plus top tokens and requested margins.
    logs = logits.double().log_softmax(-1)
    result = []
    for i, (row, logp) in enumerate(zip(logits, logs)):
        p = logp.exp()
        order = torch.topk(p, 5)
        def kl(j):
            return float((logs[j].exp() * (logs[j]-logp)).sum())
        result.append(dict(
            logit_sha=digest(row), top_ids=order.indices.tolist(), top_p=order.values.tolist(),
            tied=int((row == row.max()).sum()),
            choice_logits={k: float(row[t]) for k, t in labels.items()},
            choice_p={k: float(p[t]) for k, t in labels.items()},
            kl_from_self=kl(i % 2), kl_from_other=kl(1-i % 2)))
    return result


@torch.inference_mode()
def generate(model, tok, spec, intervention, labels=None):
    n = len(spec["arms"]) * 2
    inputs, mask, pos = prepare(spec, tok, n)
    cache = None
    ids, finished = [[] for _ in range(n)], set()
    if labels is None:
        labels = runtime.labels(tok, spec["kind"])
    for step in range(spec["cap"]):
        ctx = install(lab.get_decoder_layers(model), intervention) if step == 0 else nullcontext()
        with ctx:
            output = model(input_ids=inputs, attention_mask=mask, position_ids=pos,
                           use_cache=True, past_key_values=cache, logits_to_keep=1)
        cache = output.past_key_values
        logits = output.logits[:, -1]
        assert torch.isfinite(logits).all()
        if step == 0:
            initial = summary(logits, tok, labels)
        top = logits.max(dim=-1).indices
        for i, token in enumerate(top.tolist()):
            if i in finished:
                continue
            ids[i].append(token)
            if token in STOPS:
                finished.add(i)
        if len(finished) == n:
            break
        inputs = top[:, None]
        pos = pos[:, -1:] + 1
        mask = torch.cat((mask, mask.new_ones((n, 1))), dim=1)
    replies = []
    for i, seq in enumerate(ids):
        replies.append(dict(index=i, arm=spec["arms"][i//2], base=i%2,
            output_ids=seq, output=tok.decode(seq, skip_special_tokens=True),
            stopped=i in finished, **initial[i]))
    return dict(spec=spec, audit=intervention.audit(), replies=replies)


def records(path, schedule, run, resume):
    done = []
    if path.exists() and resume:
        done = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(done) <= len(schedule)
    for row, spec in zip(done, schedule):
        assert row["spec"] == spec and len(row["replies"]) == len(spec["arms"]) * 2
    with path.open("a" if resume else "x") as f:
        for j, spec in enumerate(schedule, 1):
            if j <= len(done):
                continue
            start = time.monotonic()
            record = run(spec)
            print(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=f)
            f.flush()
            os.fsync(f.fileno())
            print(path.stem, j, "/", len(schedule), spec["key"], "seconds",
                  round(time.monotonic()-start, 2), flush=True)
    assert len(path.read_text().splitlines()) == len(schedule)
