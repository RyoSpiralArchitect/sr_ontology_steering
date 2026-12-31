"""Exercise D3 with fake projections, a fake cache and synthetic logits only."""
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import engine as e, steering as c
from experiments.phase3d import arms as a, intervene as patch, runtime as run, verify as w

torch = e.torch


def check_projection(key, src, dst, spec, bank):
    j = c.BLOCKS.index(key)
    start, end = spec["start"], spec["end"]
    assert torch.equal(src[:, :start], dst[:, :start])
    assert torch.equal(src[:, end:], dst[:, end:])
    for k, arm in enumerate(a.ARMS):
        for i in range(2):
            row = 2*k+i
            source = src[i, start:end]
            other = src[1-i, start:end]
            expect = src[row, start:end].clone()
            # Independent reconstruction by destination site.
            for code, sl in zip(a.sites(arm, *key), (slice(1), slice(1, None))):
                if code == "keep":
                    expect[sl] = source[sl]
                elif code == "exchange":
                    expect[sl] = other[sl]
                elif code != "free":
                    sign = (2*i-1)*(-1 if code == "anti" or (code == "tag" and spec["swap"]) else 1)
                    direction = bank["role" if code == "anti" else code][j, sl]
                    expect[sl] = (source[sl].float() + sign*direction).half()
            assert torch.equal(dst[row, start:end], expect), (arm, key, i)


def checks():
    assert __debug__
    torch.manual_seed(3224)
    torch.set_num_threads(1)
    n = len(a.ARMS)*2
    bank = {k: torch.randn(64, 30, 1024)/8 for k in ("role", "tag", "random1", "random2", "random3")}
    value = torch.randn(n, 34, 1024).half()
    orig = value.clone()
    spec = dict(arms=list(a.ARMS), start=2, end=32, width=34, cap=12,
                inputs=[dict(input_ids=[2]*34), dict(input_ids=[3]*34)])
    for swap in range(2):
        spec["swap"] = swap
        edit = patch.Intervention(spec, bank)
        for key in c.BLOCKS:
            out = edit.edit(*key, value)
            check_projection(key, orig, out, spec, bank)
        assert torch.equal(value, orig)
        audit = edit.audit()
        assert audit["applied"]["sham"] == [[0, 0], [0, 0]]
        assert audit["applied"]["both"][0] == audit["applied"]["selector"][0]
        assert audit["applied"]["tail"][1] == audit["applied"]["both"][1]
        assert audit["applied"]["role_4"][0] != audit["applied"]["tag_4"][0]
    print("Both assignments, 64 K/V projections, 40 arms and two recipients matched.")

    stages = [types.SimpleNamespace(self_attn=types.SimpleNamespace(
        k_proj=torch.nn.Identity(), v_proj=torch.nn.Identity())) for _ in range(32)]

    class Net:
        model = types.SimpleNamespace(layers=stages)
        steps = 0

        def __call__(self, input_ids, past_key_values, **kwargs):
            i = self.steps
            self.steps += 1
            assert past_key_values == (i if i else None)
            assert kwargs["use_cache"] and kwargs["logits_to_keep"] == 1
            assert tuple(input_ids.shape) == (n, 34 if not i else 1)
            assert tuple(kwargs["attention_mask"].shape) == (n, 34+i)
            for block in stages:
                for p in (block.self_attn.k_proj, block.self_attn.v_proj):
                    if i:
                        assert not p._forward_hooks
                    else:
                        assert len(p._forward_hooks) == 1 and p(value).shape == value.shape
            logits = torch.zeros(n, 1, 128256).half()
            logits[:, 0, :4] = torch.tensor([2., 3., 4., 5.])
            if not i:
                logits[:, 0, 39] = 8
                logits[1, 0, 41] = 8
            else:
                logits[:, 0, 128009] = 8
            return types.SimpleNamespace(logits=logits, past_key_values=i+1)

    net = Net()
    t = types.SimpleNamespace(decode=lambda ids, **kwargs: "H")
    row, = run.generate(net, t, [spec], patch.Intervention(spec, bank))
    assert net.steps == 2 and len(row["replies"]) == n
    for j, reply in enumerate(row["replies"]):
        w.reply(spec, reply, j)
        assert reply["output_ids"] == [39, 128009] and reply["ties"] == [1+int(j == 1), 1]
    print("Hook lifetime, reference order, tie and stop accounting matched.")


if __name__ == "__main__":
    checks()
