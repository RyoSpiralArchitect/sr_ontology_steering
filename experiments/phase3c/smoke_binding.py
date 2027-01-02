"""C2 synthetic checks, including sign, clipping boundaries and label balancing."""
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import binding as b, engine as e, steering as s

torch = e.torch


def check():
    torch.manual_seed(117)
    fit = list(b.layouts(True))
    # Contrast = role + letter nuisance + order nuisance. Recover both axes.
    role = torch.randint(-6, 6, (64, 3, 1024)).float()/16
    tag = torch.randint(-12, 12, role.shape).float()/8
    order = torch.full_like(role, 0.125)
    role[1, 0] = 0
    delta = torch.stack([role + tag*(-1)**k["swap"] + order*(-1)**k["reverse"] for k in fit])
    r, g = s.derive(delta, fit)
    assert torch.equal(r, role) and torch.equal(g, tag)
    bank = s.vectors(delta, fit)
    for v in bank.values():
        assert torch.allclose(v.norm(dim=-1), role.norm(dim=-1), rtol=2e-6, atol=1e-8)
    assert not torch.equal(role, bank["random1"])
    assert torch.equal(bank["random2"], s.scramble(role, b.SEEDS["random2"]))
    # Synthetic test layout, each input row deliberately different.
    x = torch.randn(len(b.ARMS)*2, 9, 1024).half()
    orig = x.clone()
    for swap in range(2):
        test = s.Steering(dict(start=2, end=5, width=9, swap=swap), bank)
        for j, (layer, side) in enumerate(s.BLOCKS):
            y = test.edit(layer, side, x)
            assert torch.equal(x, orig)
            assert torch.equal(x[:, :2], y[:, :2]) and torch.equal(x[:, 5:], y[:, 5:])
            for k, arm in enumerate(b.ARMS):
                for i in range(2):
                    ref = x[i, 2:5].clone()
                    other = x[1-i, 2:5]
                    if arm in ("both", "selector"):
                        ref[0] = other[0]
                    if arm in ("both", "tail"):
                        ref[1:] = other[1:]
                    if arm in b.ARMS[5:]:
                        scale = {"half": .5, "double": 2, "anti": -1, "tag": (-1)**swap}.get(arm, 1)
                        step = bank.get(arm, role)[j].clone()
                        if arm == "role_selector":
                            step[1:] = 0
                        if arm == "role_tail":
                            step[0] = 0
                        ref = (ref.float() + (2*i-1)*scale*step).half()
                    assert torch.equal(ref, y[2*k+i, 2:5]), (arm, i)
        receipt = test.audit()
        assert receipt["applied"]["self"] == [0, 0] and len(receipt["natural"]) == 64
    # Decoder-only delta, sign and persistence can be tested without loading weights.
    import types
    layers = [types.SimpleNamespace(self_attn=types.SimpleNamespace(
        k_proj=torch.nn.Identity(), v_proj=torch.nn.Identity())) for _ in range(32)]
    class Decoder:
        def __init__(self):
            self.layers = layers

        def __call__(self, input_ids, **kwargs):
            assert not kwargs["use_cache"] and input_ids.shape == (2, 5)
            for block in layers:
                for layer in (block.self_attn.k_proj, block.self_attn.v_proj):
                    assert layer(x[:2, :5]).shape == (2, 5, 1024)
    model = types.SimpleNamespace(model=Decoder())
    tok = types.SimpleNamespace(eos_token_id=1)
    specs = [dict(t, width=5, start=2, end=5, inputs=[dict(input_ids=[0]*5)]*2) for t in fit]
    diff = s.contrast(model, specs[0], tok)
    assert torch.equal(diff[0], x[0, 2:5].float() - x[1, 2:5].float())
    # Store a balanced synthetic contrast and independently recompute from disk.
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        fn = s.contrast
        try:
            s.contrast = lambda model, item, tok: delta[specs.index(item)]
            first = s.estimate(path, model, tok, specs, False)
            s.contrast = None
            second = s.estimate(path, model, tok, specs, True)
            assert all(torch.equal(first[k], second[k]) for k in first)
        finally:
            s.contrast = fn
    print("C2 synthetic signs, counterbalancing, controls, intervention masks, fitting and reload OK")


if __name__ == "__main__":
    check()
