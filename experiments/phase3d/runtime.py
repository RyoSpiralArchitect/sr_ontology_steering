"""Execution on the pinned local C2 runtime. No interventions in the two measurement stages."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time

from experiments.phase3c import engine as e, binding
from experiments.phase3d import design as d

torch = e.torch
SOURCES = ("phase3d_measure.py", "experiments/phase3c/binding.py",
           *("experiments/phase3d/"+name for name in
             ("design.py", "runtime.py", "score.py", "PLAN.md")))


def check_tokens(tok, schedule):
    for word, idx in d.OUTPUTS.items():
        assert tok.encode(word, add_special_tokens=False) == [idx], word
    for word, idx in d.LETTERS.items():
        assert tok.encode(" "+word, add_special_tokens=False) == [idx], word
    tail = schedule[0]
    assert tok.decode(tail["inputs"][0]["input_ids"][tail["start"]+1:tail["end"]]) == binding.TAIL


def fingerprint(info):
    body = json.dumps(info, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


def verify_base(meta, origin):
    prior = json.loads(origin.read_text())
    assert prior["phase"] == "binding"
    for k in ("torch", "transformers", "machine", "python", "model", "device", "dtype", "stops",
              "threads", "attention", "model_hashes", "params"):
        assert meta[k] == prior[k], k
    for k in (*e.FILES, "experiments/phase3c/binding.py"):
        assert meta["script_hashes"][k] == prior["script_hashes"][k]


@torch.inference_mode()
def generate(model, tok, specs, patch=None):
    """Batch pairs only at equal width. Summaries compare each row to its own two references."""
    assert specs and len({(s["width"], s["cap"]) for s in specs}) == 1
    assert (len(specs) == 1 if patch is not None else all(s["arms"] == ["base"] for s in specs))
    ids = [r["input_ids"] for s in specs for _ in s["arms"] for r in s["inputs"]]
    inputs = torch.tensor(ids)
    n, width = inputs.shape
    assert width == specs[0]["width"]
    mask = torch.ones_like(inputs)
    pos = mask.cumsum(-1)-1
    parts, ties, gaps = ([[] for _ in ids] for _ in range(3))
    live = set(range(n))
    cache = None
    for step in range(specs[0]["cap"]):
        ctx = (e.install(e.lab.get_decoder_layers(model), patch)
               if patch is not None and step == 0 else nullcontext())
        with ctx:
            output = model(input_ids=inputs, attention_mask=mask, position_ids=pos,
                           use_cache=True, past_key_values=cache, logits_to_keep=1)
        cache = output.past_key_values
        logits = output.logits[:, -1]
        assert torch.isfinite(logits).all()
        if step == 0:
            initial = []
            j = 0
            for s in specs:
                length = 2*len(s["arms"])
                initial.extend(e.summary(logits[j:j+length], tok, d.OUTPUTS))
                j += length
            assert j == n
        values, top = logits.max(dim=-1)
        counts = (logits == values[:, None]).sum(dim=-1)
        second = logits.topk(2, dim=-1).values[:, 1]
        lead = values.float()-second.float()
        for i, token in enumerate(top.tolist()):
            if i not in live:
                continue
            parts[i].append(token)
            ties[i].append(int(counts[i]))
            gaps[i].append(float(lead[i]))
            if token in e.STOPS:
                live.remove(i)
        if not live:
            break
        pos = pos[:, -1:] + 1
        inputs = top[:, None]
        mask = torch.cat((mask, mask.new_ones((n, 1))), dim=1)
    result = []
    i = 0
    for s in specs:
        replies = []
        for j in range(len(s["arms"])*2):
            assert initial[i]["tied"] == ties[i][0]
            text = tok.decode(parts[i], skip_special_tokens=True)
            replies.append(dict(index=j, arm=s["arms"][j//2], base=j%2, output_ids=parts[i],
                                output=text, stopped=i not in live, ties=ties[i], gaps=gaps[i], **initial[i]))
            i += 1
        result.append(dict(spec=s, replies=replies, audit=patch.audit() if patch is not None else {}))
    return result


def launch(path, batches, run, resume=False):
    """One durable JSON line per batch, including incomplete answers."""
    lines = path.read_bytes().splitlines(keepends=True) if resume and path.exists() else []
    assert len(lines) <= len(batches)
    for i, raw in enumerate(lines):
        assert raw.endswith(b"\n")
        row = json.loads(raw)
        assert row["index"] == i and [r["spec"] for r in row["records"]] == batches[i]
        for r in row["records"]:
            assert len(r["replies"]) == len(r["spec"]["arms"])*2
    with path.open("a" if resume else "x") as f:
        for i, batch in enumerate(batches):
            if i < len(lines):
                continue
            t = time.monotonic()
            data = run(batch)
            assert [r["spec"] for r in data] == batch
            payload = json.dumps(dict(index=i, records=data), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":"))
            print(payload, file=f)
            f.flush()
            os.fsync(f.fileno())
            print("batch", i+1, "/", len(batches), batch[0]["key"], len(batch),
                  hashlib.sha256(payload.encode()).hexdigest(), round(time.monotonic()-t, 3), flush=True)
    assert sum(1 for _ in path.open()) == len(batches)
