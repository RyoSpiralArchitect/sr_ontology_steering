"""C3 offline, greedy and single-step drivers. No generated code is executed."""
from contextlib import nullcontext
import json
import os
import time

from transformers.cache_utils import DynamicCache
from experiments.phase3c import engine as e
from experiments.phase3c.bubbles import design as d, interventions as ops

torch = e.torch


def encoder(tok):
    chat = e.encoder(tok)
    for word, idx in d.LABELS.items():
        assert tok.encode(word, add_special_tokens=False) == [idx]

    def encode(frame, user, prefix, intro):
        text, ids = chat(frame, user)
        more = tok.encode(prefix, add_special_tokens=False)
        assert tok.decode(more) == prefix
        assert tok.decode(ids+more, skip_special_tokens=False) == text+prefix
        offset = text.index(user)
        start = tok.encode(text[:offset], add_special_tokens=False)
        assert ids[:len(start)] == start
        after = len(ids) - 5
        assert ids[after:] == [128009, 128006, 78191, 128007, 271]
        before = len(tok.encode(text[:offset]+intro, add_special_tokens=False))
        # B is the period token and may include the two line feeds.
        assert ids[before-1] in (13, 382)
        p = ["chat"]*len(start) + ["world"]*(before-len(start))
        p += ["task"]*(after-before) + ["chat"]*5
        return text, ids, more, p
    return encode


def metrics(logits, spec):
    # Compute log(p/(1-p)) without subtracting probabilities near one.
    assert torch.isfinite(logits).all()
    target, foil = spec["target"], spec["foil"]
    x = logits.double()
    best = x.max(-1)
    target_values = x[:, target].clone()
    order = torch.topk(x, 3, dim=-1)
    tied = (x == best.values[:, None]).sum(-1)
    ranks = (x > target_values[:, None]).sum(-1) + 1
    norm = x.logsumexp(-1)
    p = (target_values-norm).exp()
    probs = (order.values-norm[:, None]).exp()
    margin = target_values-x[:, foil]
    x[:, target] = -torch.inf
    odds = target_values-x.logsumexp(-1)
    return [dict(logit_sha=e.digest(row), top=int(best.indices[i]), tied=int(tied[i]),
                 top_ids=order.indices[i].tolist(), top_p=probs[i].tolist(), rank=int(ranks[i]),
                 p=float(p[i]), odds=float(odds[i]), margin=float(margin[i]),
                 target_logit=float(row[target]), foil_logit=float(row[foil]))
            for i, row in enumerate(logits)]


def lens(model, spec, states):
    """Decode 33 residuals and split the final margin into actual rounded steps."""
    assert len(states) == 96
    for i in range(1, 32):
        assert torch.equal(states[i, "in"], states[i-1, "out"])
    stack = torch.stack([states[0, "in"]]+[states[i, "out"] for i in range(32)])
    norm, output = model.model.norm, model.lm_head
    projected = output(norm(stack.flatten(0, 1)))
    data = metrics(projected, spec)
    assert output.bias is None
    contrast = (output.weight[spec["target"]].double()-output.weight[spec["foil"]].double())
    contrast *= norm.weight.double()
    scale = (stack[-1].double().square().mean(-1) + norm.variance_epsilon).rsqrt()
    result = []
    def contribution(x):
        return (x*contrast).sum(-1)*scale
    for i in range(33):
        if not i:
            change = dict(embedding=contribution(stack[0].double()).tolist())
        else:
            before, attn, end = [states[i-1, key].double() for key in ("in", "attn", "out")]
            change = dict(attention=contribution(attn-before).tolist(),
                          mlp=contribution(end-attn).tolist())
        result.append(dict(layer=i-1, scores=data[2*i:2*i+2], writes=change))
    return result


def repeat_cache(past, repeats):
    fresh = DynamicCache([(layer.keys.repeat(repeats, 1, 1, 1),
                           layer.values.repeat(repeats, 1, 1, 1)) for layer in past.layers])
    assert len(fresh.layers) == 32 and fresh.get_seq_length() == past.get_seq_length()
    return fresh


class Sweep:
    def __init__(self, model):
        self.model = model
        self.key = None
        self.past = None

    @torch.inference_mode()
    def __call__(self, spec):
        model = self.model
        ids = torch.tensor([r["input_ids"] for r in spec["inputs"]])
        ix = spec["layer"]
        if self.key != spec["point"]:
            self.key = spec["point"]
            self.past = model.model(input_ids=ids[:, :-1], attention_mask=torch.ones_like(ids[:, :-1]),
                                    use_cache=True).past_key_values
        assert self.past.get_seq_length() == spec["width"]-1
        copies = len(spec["arms"])
        step = ids[:, -1:].repeat(copies, 1)
        past = repeat_cache(self.past, copies)
        layers = e.lab.get_decoder_layers(model)
        jobs = ops.scan_jobs(layers[ix], spec)
        snapshots = {}
        if ix == 0:
            jobs.extend(ops.lens_jobs(layers, snapshots))
        with ops.install(jobs):
            out = model(input_ids=step, attention_mask=torch.ones((len(step), spec["width"]),
                        dtype=torch.long), position_ids=torch.full_like(step, spec["width"]-1),
                        use_cache=True, past_key_values=past, logits_to_keep=1)
        assert self.past.get_seq_length() == spec["width"]-1
        assert out.past_key_values.get_seq_length() == spec["width"]
        replies = metrics(out.logits[:, -1], spec)
        for i, row in enumerate(replies):
            row.update(arm=spec["arms"][i//2], base=i % 2, index=i)
        return dict(spec=spec, replies=replies, lens=lens(model, spec, snapshots) if ix == 0 else [])


@torch.inference_mode()
def run(model, tok, spec, chosen):
    story, single = spec["stage"] == "story", spec["stage"] == "read"
    mult = 1 if story else len(spec["arms"])
    x = torch.tensor([r["input_ids"] for r in spec["inputs"]]*mult)
    mask = torch.ones_like(x)
    pos = mask.cumsum(-1)-1
    assert x.size(1) == spec["width"]
    past, replies = None, None
    ids, done = [[] for _ in range(len(x))], set()
    for step in range(spec["cap"]):
        ctx = ops.hooks(model, spec, chosen) if step == 0 else nullcontext()
        with ctx:
            output = model(input_ids=x, attention_mask=mask, position_ids=pos,
                           use_cache=not single, past_key_values=past, logits_to_keep=1)
        past = output.past_key_values
        logits = output.logits[:, -1]
        assert torch.isfinite(logits).all()
        if step == 0:
            replies = metrics(logits, spec)
        if single:
            assert past is None
            break
        top = logits.max(-1).indices
        for i, token in enumerate(top.tolist()):
            if i not in done:
                ids[i].append(token)
                if token in e.STOPS:
                    done.add(i)
        if len(done) == len(x):
            break
        x = top[:, None]
        pos = pos[:, -1:] + 1
        mask = torch.cat([mask, mask.new_ones((len(x), 1))], 1)
    for i, row in enumerate(replies):
        row.update(arm=spec["arms"][i if story else i//2], base=i if story else i % 2, index=i)
        if not single:
            row.update(output_ids=ids[i], output=tok.decode(ids[i], skip_special_tokens=True),
                       stopped=i in done)
    return dict(spec=spec, replies=replies)


def records(path, specs, work, resume):
    n, size = d.STAGES[path.stem]
    assert len(specs) == n
    done = []
    if path.exists() and resume:
        done = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(done) <= n
        for item, spec in zip(done, specs):
            assert item["spec"] == spec and len(item["replies"]) == size
    with path.open("a" if resume else "x") as f:
        for i, spec in enumerate(specs[len(done):], len(done)+1):
            start = time.monotonic()
            result = work(spec)
            assert result["spec"] == spec and len(result["replies"]) == size
            print(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=f)
            f.flush()
            os.fsync(f.fileno())
            print(path.stem, i, "/", n, spec["key"], "seconds",
                  round(time.monotonic()-start, 2), flush=True)
            done.append(result)
    print("sealed", path.name, e.runtime.sep.sha(path), flush=True)
    return done
