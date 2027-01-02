"""C3 plumbing check using a tiny random decoder. No checkpoint is opened."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from transformers import LlamaConfig, LlamaForCausalLM
from experiments.phase3c.bubbles import design as d, runtime as r

torch = r.torch


def verify(result, source=0, destination=2, swapped=False):
    a = result["replies"]
    for i in (0, 1):
        donor = a[source + (1-i if swapped else i)]
        other = a[destination+i]
        assert donor["logit_sha"] == other["logit_sha"]
        assert donor.get("output_ids") == other.get("output_ids")


def main():
    torch.manual_seed(17461)
    cfg = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=32, num_hidden_layers=32,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                      max_position_embeddings=32, attn_implementation="sdpa")
    model = LlamaForCausalLM(cfg).to(dtype=torch.float16).eval()
    tok = SimpleNamespace(decode=lambda ids, **kwargs: str(ids))
    spec = dict(width=7, inputs=[dict(input_ids=[2, 4+i, 7, 8, 9, 10, 11]) for i in range(2)],
                noun=1, spans=["chat", "noun", "world", "task", "chat", "prefix", "of"],
                cap=1, point="B", layer=0, target=21, foil=4)
    sweep = r.Sweep(model)
    one = sweep(dict(spec, arms=d.SCAN, stage="scan"))
    last = sweep(dict(spec, arms=d.SCAN, stage="scan", layer=31))
    assert len(one["lens"]) == 33 and len(one["replies"]) == 74
    verify(one)
    verify(last)
    verify(last, 0, 8, True)
    assert one["replies"][0]["logit_sha"] == last["replies"][0]["logit_sha"]
    assert one["replies"][0]["logit_sha"] != one["replies"][1]["logit_sha"]
    assert abs(one["lens"][-1]["scores"][0]["margin"]-one["replies"][0]["margin"]) < 0.01
    choice = dict(H=[[11, 23]], H4=[[11, 23], [12, 9], [11, 22], [15, 20]],
                  control=[[11, 7]], control4=[[11, 7], [12, 25], [11, 6], [15, 4]], D=2)
    for stage, arms in [("window", d.WINDOW), ("transfer", d.TEST), ("read", d.READ)]:
        out = r.run(model, tok, dict(spec, stage=stage, arms=arms, cap=1 if stage == "read" else 3), choice)
        verify(out)
        if stage == "read":
            verify(out, 4, 6)
        else:
            verify(out, 0, 4, True)
            assert all(len(q["output_ids"]) == 3 for q in out["replies"])
        if stage == "transfer":
            test = out["replies"][d.TEST.index("H")*2]
        if stage == "read":
            assert out["replies"][4]["logit_sha"] == test["logit_sha"]
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    print("C3 random miniature decoder, frozen caches, projection swaps, GQA isolation and teardown OK")


if __name__ == "__main__":
    main()
