"""C2. Learn from task-free, label-balanced contexts and intervene before queries."""
import hashlib
import json
import sys

import numpy as np
from experiments.phase3c import binding as b, engine as e

torch = e.torch
SIDES = ("k", "v")
BLOCKS = [(i, s) for i in range(32) for s in SIDES]


def encoder(tok):
    complete = e.encoder(tok)
    def make(frame, user, truncated):
        text, ids = complete(frame, user)
        if truncated:
            # Remove the turn delimiter and generation header before the model sees it.
            assert frame == "native" and text.count(user) == 1
            text = text[:text.index(user)+len(user)]
            keep = tok.encode(text, add_special_tokens=False)
            assert ids[:len(keep)] == keep and tok.decode(keep) == text
            return text, keep
        return text, ids
    return make


class Capture:
    def __init__(self, spec):
        self.spec = spec
        self.delta = {}

    def edit(self, layer, side, value):
        assert tuple(value.shape) == (2, self.spec["width"], 1024)
        start = self.spec["start"]
        cut = value[:, start:].float()
        self.delta[layer, side] = cut[0] - cut[1]
        return value


@torch.inference_mode()
def contrast(model, spec, tok):
    recorder = Capture(spec)
    ids, mask, pos = e.prepare(spec, tok, 2)
    with e.install(e.lab.get_decoder_layers(model), recorder):
        # Decoder only. No answer logits, no teacher-forced continuation.
        model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
    return torch.stack([recorder.delta[key] for key in BLOCKS])


def derive(deltas, fit):
    # Compute in fixed order. The first selector in each pair always denotes fish.
    assert deltas.size(0) == len(fit) == 16
    role, tag = torch.zeros_like(deltas[0]), torch.zeros_like(deltas[0])
    for delta, design in zip(deltas, fit):
        role += delta
        tag += delta if design["swap"] == 0 else -delta
    return role / len(fit), tag / len(fit)


def unit_match(x, reference):
    norm = x.norm(dim=-1, keepdim=True)
    desired = reference.norm(dim=-1, keepdim=True)
    assert not ((norm == 0) & (desired != 0)).any()
    matched = x * (desired / norm.masked_fill(norm == 0, 1))
    assert torch.allclose(matched.norm(dim=-1, keepdim=True), desired, rtol=2e-6, atol=1e-8)
    return matched


def scramble(role, seed):
    # One independent signed coordinate permutation per projection.
    # Preserve the norm and cross-position geometry within that projection.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    control = torch.empty_like(role)
    for i, block in enumerate(role):
        perm = torch.randperm(block.size(-1), generator=gen)
        sign = torch.randint(0, 2, (block.size(-1),), generator=gen) * 2 - 1
        control[i] = block.index_select(1, perm) * sign
    assert torch.allclose(control.norm(dim=-1), role.norm(dim=-1), rtol=2e-6, atol=1e-8)
    return control


def vectors(deltas, fit):
    role, tag = derive(deltas, fit)
    bank = dict(role=role, tag=unit_match(tag, role))
    for arm, seed in b.SEEDS.items():
        bank[arm] = scramble(role, seed)
    assert role.norm() > 0 and all(torch.isfinite(arr).all() for arr in bank.values())
    return bank


def estimate(out, model, tok, fit, resume):
    # Persist paired differences only. A complete fit is reused on continuation.
    path = out/"fit.json"
    arr = out/"deltas.npy"
    assert sys.byteorder == "little"
    if path.exists():
        assert resume
        deltas = torch.from_numpy(np.load(arr, allow_pickle=False))
    else:
        assert not arr.exists()
        deltas = torch.stack([contrast(model, spec, tok) for spec in fit])
    assert deltas.dtype == torch.float32 and tuple(deltas.shape) == (
        len(fit), len(BLOCKS), fit[0]["end"] - fit[0]["start"], 1024)
    bank = vectors(deltas, fit)
    info = dict(training=fit, shape=list(deltas.shape), dtype="float32",
                differences=[e.digest(t) for t in deltas],
                vectors={k: dict(sha=e.digest(v), norm=v.double().norm().item(),
                          site_norm=v.double().norm(dim=-1).tolist()) for k, v in bank.items()})
    if path.exists():
        assert json.loads(path.read_text()) == info
    else:
        with arr.open("xb") as f:
            np.save(f, deltas.numpy(), allow_pickle=False)
        with path.open("x") as f:
            print(json.dumps(info, allow_nan=False, separators=(",", ":")), file=f)
    print("task-free fit", info["shape"], info["vectors"]["role"]["sha"], flush=True)
    return bank


def stats(a, b):
    # Receiver displacement norm, donor norm and inner product.
    return torch.stack([a.norm(), b.norm(), (a*b).sum()])


class Steering:
    """Clamp the complete pre-query window for every edited row in every layer."""
    def __init__(self, spec, bank):
        self.spec = spec
        self.bank = bank
        self.natural = {}
        self.actual = {}
        self.checksum = hashlib.sha256()

    def edit(self, layer, side, value):
        start, end = self.spec["start"], self.spec["end"]
        assert tuple(value.shape) == (len(b.ARMS)*2, self.spec["width"], 1024)
        src = value[:2, start:end].clone()
        assert tuple(src.shape) == (2, self.bank["role"].size(1), 1024)
        j = 2*layer + SIDES.index(side)
        d = self.bank["role"][j]
        delta = src[0].float() - src[1].float()
        self.checksum.update(delta.contiguous().numpy().tobytes())
        self.natural[layer, side] = torch.stack([stats(delta[:1], d[:1]), stats(delta[1:], d[1:])])

        def offset(vector):
            return torch.stack([src[0].float() - vector, src[1].float() + vector]).half()

        def mix(a, c):
            return torch.cat([a[:, :1], c[:, 1:]], dim=1)

        other = src.flip(0)
        role = offset(d)
        # Drive the nuisance letter axis toward the opposite tag, using the
        # first/second tag correspondence, regardless of mention order.
        tag = self.bank["tag"][j] * (-1 if self.spec["swap"] else 1)
        arms = dict(self=src, both=other, selector=mix(other, src), tail=mix(src, other),
                    role=role, anti=offset(-d), tag=offset(tag), half=offset(d/2),
                    double=offset(2*d), role_selector=mix(role, src), role_tail=mix(src, role))
        for name in b.SEEDS:
            arms[name] = offset(self.bank[name][j])
        changes = torch.stack([arms[name] for name in b.ARMS[1:]])
        assert torch.isfinite(changes).all()
        changed = value.clone()
        changed[2:, start:end] = changes.flatten(0, 1)
        assert torch.equal(changed[:2], value[:2]) and torch.equal(changed[2:4, start:end], src)
        assert torch.equal(changed[4:6, start:end], other)
        assert torch.equal(changed[:, :start], value[:, :start])
        assert torch.equal(changed[:, end:], value[:, end:])
        self.actual[layer, side] = (changes.float() - src.float()).square().sum(dim=(-2, -1))
        return changed

    def audit(self):
        assert set(self.natural) == set(self.actual) == set(BLOCKS)
        actual = torch.stack([self.actual[key] for key in BLOCKS]).double().sum(0).sqrt()
        return dict(natural=[self.natural[key].tolist() for key in BLOCKS],
                    natural_sha=self.checksum.hexdigest(),
                    applied={name: row.tolist() for name, row in zip(b.ARMS[1:], actual)})
