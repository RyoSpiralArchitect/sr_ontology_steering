"""Exercise hook routing on synthetic projection modules only. No weights."""
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import engine as e, boundary as b


def check():
    torch = e.torch
    x = torch.arange(80, dtype=torch.float16).reshape(10, 8, 1).expand(10, 8, 1024).clone()
    source = x.clone()
    spec = dict(width=8, positions=[1, 2], inputs=[dict(input_ids=[5]*6), dict(input_ids=[7]*6)])
    layers = [SimpleNamespace(self_attn=SimpleNamespace(k_proj=torch.nn.Identity(),
                    v_proj=torch.nn.Identity())) for _ in range(32)]
    test = b.Boundary(spec)
    with e.install(layers, test):
        for layer in layers:
            for proj in (layer.self_attn.k_proj, layer.self_attn.v_proj):
                y = proj(x)
                for i, pattern in enumerate(("SS", "LL", "SS", "LL", "LS", "SL", "SL", "LS", "LL", "SS")):
                    for j, char in enumerate(pattern, 3):
                        assert torch.equal(y[i, j], source[int(char == "L"), j])
                assert torch.equal(source, x)
                assert torch.equal(source[:, :3], y[:, :3]) and torch.equal(source[:, 5:], y[:, 5:])
    assert len(test.audit()["distance"]) == 64
    for layer in layers:
        assert layer.self_attn.v_proj(x) is x and layer.self_attn.k_proj(x) is x
    # Deliberate exceptions must also remove all installed hooks.
    try:
        with e.install(layers, test):
            raise ArithmeticError
    except ArithmeticError:
        pass
    assert all(not getattr(t.self_attn, s + "_proj")._forward_hooks for t in layers for s in ("k","v"))
    print("C1 synthetic two-site routing, immutable source, padding and hook teardown OK")


if __name__ == "__main__":
    check()
