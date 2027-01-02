"""Bound the norm of the unedited C2 K/V window without running the model.

Only --capture reads the exact local weights. It returns scalar bounds per
projection and fingerprints. The remaining operations use the standard library.
See CAPS.md for arithmetic conditions and proof.
"""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import sys


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def weights(manifest):
    out = {}
    for line in manifest.read_text().splitlines():
        if "  furnace8/" in line:
            h, file = line.split("  furnace8/")
            assert len(h) == 64 and Path(file).name == file
            out[file] = h
    assert len(out) == 4
    return out


def capture(model, manifest, meta):
    import torch
    import transformers
    from safetensors import safe_open
    assert torch.__version__ == meta["torch"] and transformers.__version__ == meta["transformers"]
    assert torch.get_num_threads() == 1
    shards = weights(manifest)
    assert all(digest(model/name) == h for name, h in shards.items())
    cfg = "config.json"
    idx = "model.safetensors.index.json"
    config = json.loads((model/cfg).read_text())
    for name in (cfg, idx):
        assert digest(model/name) == meta["model_hashes"][name]
    assert config["model_type"] == "llama" and config["rms_norm_eps"] > 0
    assert config["attention_bias"] is False
    assert (config["num_hidden_layers"], config["hidden_size"]) == (32, 4096)
    files = json.loads((model/idx).read_text())["weight_map"]

    def load(layer, suffix):
        name = f"model.layers.{layer}.{suffix}.weight"
        assert files[name] in shards
        with safe_open(model/files[name], framework="pt", device="cpu") as src:
            tensor = src.get_tensor(name)
            assert tensor.dtype == torch.bfloat16
            values = tensor.half().double().abs()
            assert torch.isfinite(values).all()
            return values

    def upward(value):
        assert 0 < value < 1e5
        return math.ceil(value*1.000001*100000)

    bounds = []
    for layer in range(32):
        gamma = load(layer, "input_layernorm")
        assert gamma.shape == (4096,)
        for projection in "kv":
            w = load(layer, "self_attn."+projection+"_proj")
            assert w.shape == (1024, 4096)
            a = w*gamma
            z = torch.ones(1024, dtype=torch.float64)
            for _ in range(4):
                z = a @ (a.T @ z)
                z = (z/z.max()).clamp_min(1e-10)
            # Every strictly positive z supplies a bound. No convergence assumption.
            ratios = (a @ (a.T @ z))/z
            assert bool((z > 0).all()) and torch.isfinite(ratios).all()
            bounds.append(dict(layer=layer, projection=projection,
                               scaled_upper=upward(math.sqrt(ratios.max().item())),
                               frobenius_upper=upward(w.norm().item())))
    return dict(script=digest(Path(__file__)), weights=shards, torch=meta["torch"],
                transformers=meta["transformers"], config=meta["model_hashes"][cfg],
                index=meta["model_hashes"][idx], denominator=100000, bounds=bounds)


def stack(receipt):
    assert receipt["denominator"] == 100000
    blocks = receipt["bounds"]
    assert [(r["layer"], r["projection"]) for r in blocks] == [
        (i, label) for i in range(32) for label in "kv"]
    # Arithmetic details in CAPS.md. Compare bounds by integers.
    u, q = F(1, 2048), F(1, 2**25)
    gain = F(214, 100)
    assert gain**11 > 2**12
    assert F(11, 6)**12 < 2047
    total = F(0)
    for r in blocks:
        assert all(type(r[k]) is int and r[k]>0 for k in ("scaled_upper", "frobenius_upper"))
        op, norm = F(r["scaled_upper"], 100000), F(r["frobenius_upper"], 100000)
        inputs = (1+u)*65*op + 64*q*norm
        cap = gain*((1+u)*inputs + 4096*q*32)
        total += 30*cap*cap
    bound = math.isqrt(total.numerator//total.denominator)+1
    assert (bound-1)**2 <= total <= bound**2
    return bound


def verify(receipt, manifest, meta):
    assert receipt["weights"] == weights(manifest)
    assert receipt["script"] == digest(Path(__file__))
    assert receipt["config"] == meta["model_hashes"]["config.json"]
    assert receipt["index"] == meta["model_hashes"]["model.safetensors.index.json"]
    assert all(receipt[k] == meta[k] for k in ("torch", "transformers"))
    return stack(receipt)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("meta", type=Path)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--capture", type=Path, help="Local model directory, no model forward pass")
    args = cli.parse_args()
    meta = json.loads(args.meta.read_text())
    if args.capture:
        result = capture(args.capture, args.manifest, meta)
        with args.receipt.open("x") as out:
            print(json.dumps(result, indent=2, allow_nan=False), file=out)
    print("C2 stack bound", verify(json.loads(args.receipt.read_text()), args.manifest, meta))
