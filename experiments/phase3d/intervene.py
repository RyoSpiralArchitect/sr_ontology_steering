"""K/V clamps at the one-token selector. The untouched pair always occupies rows zero and one."""
import hashlib
import sys

from experiments.phase3c import audit as v, engine as e, steering as c
from experiments.phase3d import arms as a, verify as w

torch = e.torch
MASKS = {p: [a.sites(arm, *p) for arm in a.ARMS] for p in c.BLOCKS}


def load_fit(path):
    assert sys.byteorder == "little"
    for name in ("fit.json", "deltas.npy", "meta.json"):
        assert v.sha(path/name) == w.C2[name], name
    fit = v.read(path/"fit.json")
    raw = torch.from_numpy(c.np.load(path/"deltas.npy", allow_pickle=False))
    assert tuple(raw.shape) == (16, 64, 30, 1024) and raw.dtype == torch.float32
    assert [e.digest(x) for x in raw] == fit["differences"]
    bank = c.vectors(raw, fit["training"])
    assert {k: e.digest(x) for k, x in bank.items()} == {k: x["sha"] for k, x in fit["vectors"].items()}
    return bank, fit["training"][0]["tail"]


class Intervention:
    def __init__(self, spec, bank):
        assert spec["arms"] == list(a.ARMS)
        self.spec = spec
        self.bank = bank
        self.natural = {}
        self.distance = {}
        self.digests = {}

    def edit(self, layer, side, value):
        start, end = self.spec["start"], self.spec["end"]
        assert tuple(value.shape) == (len(a.ARMS)*2, self.spec["width"], 1024)
        assert end-start == self.bank["role"].size(1)
        key = layer, side
        assert key not in self.natural
        j = 2*layer + c.SIDES.index(side)
        src = value[:2, start:end].clone()
        delta = src[0].float()-src[1].float()
        self.digests[key] = delta.contiguous().numpy().tobytes()
        d = self.bank["role"][j]
        self.natural[key] = torch.stack([c.stats(delta[:1].double(), d[:1].double()),
                                         c.stats(delta[1:].double(), d[1:].double())])

        def offset(vector):
            return torch.stack([src[0].float()-vector, src[1].float()+vector]).half()

        source = dict(keep=src, exchange=src.flip(0), anti=offset(-d))
        for name, vec in self.bank.items():
            mult = -1 if name == "tag" and self.spec["swap"] else 1
            source[name] = offset(vec[j]*mult)

        changed = value.clone()
        shape = (len(a.ARMS), 2, end-start, 1024)
        window = changed[:, start:end].view(shape)
        original = value[:, start:end].view(shape)
        for k, (s, t) in enumerate(MASKS[key]):
            if s != "free":
                window[k, :, 0] = source[s][:, 0]
            if t != "free":
                window[k, :, 1:] = source[t][:, 1:]
        assert torch.equal(changed[:2], value[:2]) and torch.isfinite(window).all()
        assert torch.equal(changed[:, :start], value[:, :start])
        assert torch.equal(changed[:, end:], value[:, end:])
        for k, (s, t) in enumerate(MASKS[key]):
            assert torch.equal(window[k, :, 0], (original[k] if s == "free" else source[s])[:, 0])
            assert torch.equal(window[k, :, 1:], (original[k] if t == "free" else source[t])[:, 1:])

        # Free tail movements are observed responses, never counted as clamped doses.
        sq = (window.float() - src.float()).square()
        self.distance[key] = torch.stack([sq[:, :, 0].sum(-1), sq[:, :, 1:].sum((-2, -1))])
        return changed

    def audit(self):
        assert set(self.natural) == set(self.distance) == set(self.digests) == set(c.BLOCKS)
        h = hashlib.sha256()
        for key in c.BLOCKS:
            h.update(self.digests[key])
        dist = torch.stack([self.distance[key] for key in c.BLOCKS]).double()
        # First dimension is (block, projection) in K then V order.
        doses = dist.sum(0).sqrt().permute(1, 0, 2).tolist()
        tails = dist[:, 1].view(8, 8, len(a.ARMS), 2).sum(1).sqrt().permute(1, 0, 2).tolist()
        return dict(natural_sha=h.hexdigest(), natural=[self.natural[k].tolist() for k in c.BLOCKS],
                    applied=dict(zip(a.ARMS, doses)), tail_by_band=dict(zip(a.ARMS, tails)))
