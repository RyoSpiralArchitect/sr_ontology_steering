"""Audit C2 norm precision using the archived, task-free contrasts only.

Capture needs the original torch runtime. Verification of the receipt and
comparison with each test batch use the standard library. No labels or
test responses are used to make the receipt.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def capture(dataset):
    import numpy as np
    import torch

    meta = json.loads((dataset/"meta.json").read_text())
    assert (torch.__version__, torch.get_num_threads(), np.__version__) == (
        meta["torch"], meta["threads"], meta["numpy"])
    assert sys.byteorder == "little"
    changes = torch.from_numpy(np.load(dataset/"deltas.npy", allow_pickle=False))
    assert tuple(changes.shape) == (16, 64, 30, 1024) and changes.dtype == torch.float32
    # Preserve the order of addition. Do not use parallel mean over examples.
    direction = torch.zeros_like(changes[0])
    for change in changes:
        direction.add_(change)
    direction.div_(16)
    sha = hashlib.sha256(direction.numpy().tobytes()).hexdigest()
    fit = json.loads((dataset/"fit.json").read_text())
    assert sha == fit["vectors"]["role"]["sha"]
    norms = []
    for layer in direction:
        pair = []
        for matrix in (layer[:1], layer[1:]):
            direct = torch.linalg.vector_norm(matrix)
            reference = torch.linalg.vector_norm(matrix.to(torch.float64))
            pair.append(dict(fp32=direct.item(), fp64=reference.item()))
        norms.append(pair)
    return dict(direction_sha256=sha, contrasts_sha256=digest(dataset/"deltas.npy"),
                script_sha256=digest(Path(__file__)), torch=torch.__version__,
                threads=torch.get_num_threads(), spans=norms)


def read(dataset, info):
    path = dataset.parents[1]/"checks/c2-norms.json"
    if not path.is_file():
        return None
    r = json.loads(path.read_text())
    meta = json.loads((dataset/"meta.json").read_text())
    assert (r["torch"], r["threads"]) == (meta["torch"], meta["threads"])
    assert r["contrasts_sha256"] == digest(dataset/"deltas.npy")
    assert r["script_sha256"] == digest(Path(__file__))
    role = info["vectors"]["role"]
    assert r["direction_sha256"] == role["sha"]
    assert len(r["spans"]) == 64
    for j, pair in enumerate(r["spans"]):
        assert len(pair) == 2
        for n, value in enumerate(pair):
            sites = role["site_norm"][j]
            expected = math.hypot(*(sites[:1] if n == 0 else sites[1:]))
            assert math.isclose(value["fp64"], expected, rel_tol=1e-10, abs_tol=1e-12)
            assert 0 <= value["fp32"] < math.inf
    return r["spans"]


def comparison(record, reference, replica):
    for j, pair in enumerate(record["audit"]["natural"]):
        for part, (_, measured, _) in enumerate(pair):
            sites = reference[j]
            expected = math.hypot(*(sites[:1] if part == 0 else sites[1:]))
            direct = replica[j][part]["fp32"]
            yield dict(key=record["spec"]["key"], layer=j//2, projection="kv"[j%2],
                       span=("selector", "tail")[part], recorded=measured, fp32=direct,
                       fp64=replica[j][part]["fp64"], from_sites=expected,
                       abs_error=abs(measured-expected),
                       relative_error=abs(measured-expected)/expected if expected else None,
                       original_check=math.isclose(measured, expected, rel_tol=5e-6, abs_tol=1e-8),
                       exact_fp32=measured == direct)


def compare_all(dataset, out):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.phase3c import audit as v
    info = v.read(dataset/"fit.json")
    receipt = read(dataset, info)
    assert receipt is not None
    records = v.load(dataset/"rows.jsonl")
    rows = [x for record in records for x in comparison(
        record, info["vectors"]["role"]["site_norm"], receipt)]
    assert len(rows) == 272*128
    misses = [r for r in rows if not r["original_check"]]
    report = dict(comparisons=len(rows), original_failed=len(misses),
                  failed_positions=sorted({(x["layer"], x["projection"], x["span"]) for x in misses}),
                  exact_replays=sum(r["exact_fp32"] for r in rows),
                  max_relative=max(r["relative_error"] or 0 for r in rows))
    v.write(out, dict(norms=rows), report)
    print(report)
    assert all(r["exact_fp32"] for r in rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--capture", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.capture:
        receipt = capture(args.data)
        with args.capture.open("x") as stream:
            print(json.dumps(receipt, allow_nan=False, indent=2), file=stream)
        print("Recomputed 128 FP32 and FP64 norms", receipt["direction_sha256"])
    else:
        compare_all(args.data, args.out or args.data.parents[1]/"tables/precision")
