"""Only donor exchanges, with no learned direction. Recompute the tail for every window."""
import hashlib

from experiments.phase3c import engine as e
from experiments.phase3d.compact import masks as m

torch = e.torch
KEYS = [(i, s) for i in range(32) for s in ("k", "v")]


class Clamp:
    def __init__(self, spec):
        self.spec = spec
        self.arms = tuple(spec["arms"])
        assert self.arms in (m.WIDE, m.SHORT)
        self.natural = {}
        self.doses = {}
        self.parts = {}

    def edit(self, layer, side, value):
        key = layer, side
        s, t = self.spec["start"], self.spec["end"]
        assert t-s == 30 and key not in self.natural
        n = len(self.arms)
        assert tuple(value.shape) == (2*n, self.spec["width"], 1024)
        src = value[:2, s:t].clone()
        other = src.flip(0)
        diff = src[0].float()-src[1].float()
        self.parts[key] = diff.contiguous().numpy().tobytes()
        self.natural[key] = torch.stack([diff[0].double().norm(), diff[1:].double().norm()])
        changed = value.clone()
        block = changed[:, s:t].view(n, 2, 30, 1024)
        original = value[:, s:t].view(n, 2, 30, 1024)
        for k, arm in enumerate(self.arms):
            target = block[k]
            left, tail = m.sites(arm, layer, side)
            sources = dict(keep=src, exchange=other, free=original[k])
            target[:, 0] = sources[left][:, 0]
            target[:, 1:] = sources[tail][:, 1:]
            assert torch.equal(target[:, 0], sources[left][:, 0])
            assert torch.equal(target[:, 1:], sources[tail][:, 1:])
        assert torch.equal(value[:2], changed[:2]) and torch.isfinite(block).all()
        assert torch.equal(block[1], src) and torch.equal(block[2], other)
        assert torch.equal(value[:, :s], changed[:, :s]) and torch.equal(value[:, t:], changed[:, t:])
        squares = (block.float() - src.float()).square()
        self.doses[key] = torch.stack([squares[:, :, 0].sum(-1), squares[:, :, 1:].sum((-2, -1))])
        return changed

    def audit(self):
        assert set(self.parts) == set(self.natural) == set(self.doses) == set(KEYS)
        digest = hashlib.sha256()
        for key in KEYS:
            digest.update(self.parts[key])
        dist = torch.stack([self.doses[k] for k in KEYS]).double().sum(0).sqrt()
        return dict(natural_sha=digest.hexdigest(), natural=[self.natural[k].tolist() for k in KEYS],
                    applied=dict(zip(self.arms, dist.permute(1, 0, 2).tolist())))
