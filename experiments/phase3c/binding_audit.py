"""C2 fit, schedule, intervention geometry and evidence validation without weights."""
import array
import ast
import hashlib
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import binding as b, audit as v, precision

DIMS = [16, 64, 30, 1024]


def designs(info, records):
    # Rebuild the schedule from the literal prompts using recorded tokenization.
    encoded, prefixes = {}, {}
    tail = info["training"][0]["tail"]
    assert len(tail) == 29
    for truncated, collection in [(True, info["training"]), (False, [r["spec"] for r in records])]:
        for spec in collection:
            for r in spec["inputs"]:
                v.check_prompt(r, spec["frame"], truncated)
                key = spec["frame"], r["user"], truncated
                assert key not in encoded
                encoded[key] = r["text"], r["input_ids"]
                prefix = r["input_ids"][:spec["end"]]
                pair = spec["layout"], r["role"]
                assert prefixes.setdefault(pair, prefix) == prefix
                assert prefix[spec["start"]+1:] == tail
                assert prefix[spec["start"]] == b.SELECTOR[r["tag"]]
    fit, test = b.design(lambda *key: encoded[key])
    assert fit == info["training"] and len(records) == len(test)
    assert len(encoded) == 576 and len(prefixes) == 64
    return test


def header(stream):
    # Only the fixed, non-pickle NumPy format used by the C2 writer.
    assert stream.read(8) == b"\x93NUMPY\x01\x00"
    length = struct.unpack("<H", stream.read(2))[0]
    assert 0 < length < 512
    data = ast.literal_eval(stream.read(length).decode("ascii").strip())
    assert data == dict(descr="<f4", fortran_order=False, shape=tuple(DIMS))


def blocks(path, info):
    with path.open("rb") as f:
        header(f)
        length = 4*math.prod(DIMS[1:])
        assert len(info["differences"]) == DIMS[0]
        for h in info["differences"]:
            buf = f.read(length)
            assert len(buf) == length and hashlib.sha256(buf).hexdigest() == h
            yield buf
        assert not f.read(1)


def recalculate(path, info):
    """Repeat the ordered FP32 sum, rounding after every addition."""
    assert sys.byteorder == "little" and array.array("f").itemsize == 4
    width = math.prod(DIMS[1:])
    acc = array.array("f", [0.0]) * width
    for buf in blocks(path, info):
        values = memoryview(buf).cast("f")
        for i, x in enumerate(values):
            acc[i] += x
    for i, x in enumerate(acc):
        acc[i] = x / DIMS[0]
    assert hashlib.sha256(acc).hexdigest() == info["vectors"]["role"]["sha"]
    norms = info["vectors"]["role"]["site_norm"]
    for i in range(DIMS[1]):
        for j in range(DIMS[2]):
            lo = (i*DIMS[2]+j)*DIMS[3]
            actual = math.sqrt(math.fsum(x*x for x in acc[lo:lo+DIMS[3]]))
            assert math.isclose(actual, norms[i][j], rel_tol=1e-10, abs_tol=1e-12)


def check_fit(info):
    assert info["shape"] == DIMS and info["dtype"] == "float32"
    assert len(info["differences"]) == 16 and all(v.issha(x) for x in info["differences"])
    bank = info["vectors"]
    assert set(bank) == {"role", "tag", *b.SEEDS}
    reference = bank["role"]["site_norm"]
    assert len(reference) == 64 and all(len(row) == 30 for row in reference)
    assert len({c["sha"] for c in bank.values()}) == 5
    for entry in bank.values():
        assert v.issha(entry["sha"])
        assert len(entry["site_norm"]) == 64
        assert all(len(row) == 30 for row in entry["site_norm"])
        for src, dst in zip(reference, entry["site_norm"]):
            assert all(math.isclose(x, y, rel_tol=2e-6, abs_tol=1e-8) and 0 <= y < math.inf
                       for x, y in zip(src, dst))
        assert math.isclose(math.hypot(*(x for row in entry["site_norm"] for x in row)),
                            entry["norm"], rel_tol=1e-10) and entry["norm"] > 0


def geometry(record, reference, replica=None):
    spec, audit = record["spec"], record["audit"]
    stats, actual = audit["natural"], audit["applied"]
    assert len(stats) == 64 and set(actual) == set(b.ARMS[1:])
    assert v.issha(audit["natural_sha"])
    assert actual["self"] == [0, 0]
    assert all(len(d) == 2 and all(0 <= v < math.inf for v in d) for d in actual.values())
    for i in (0, 1):
        for all_, front, tail in (("both", "selector", "tail"),
                                   ("role", "role_selector", "role_tail")):
            assert math.isclose(actual[all_][i], math.hypot(actual[front][i], actual[tail][i]),
                                rel_tol=2e-6, abs_tol=1e-8)
    for name in ("selector", "tail", "both"):
        assert actual[name][0] == actual[name][1]
    out = []
    for j, parts in enumerate(stats):
        assert len(parts) == 2
        for part, (change, direction, dot) in enumerate(parts):
            expected = reference[j][:1] if part == 0 else reference[j][1:]
            assert 0 <= change < math.inf and math.isfinite(dot)
            if replica is None:
                # Original cross-precision check. The archived run fails at block 4 V.
                assert math.isclose(direction, math.hypot(*expected), rel_tol=5e-6, abs_tol=1e-8)
            else:
                # Independently recomputed from the fit without any evaluation rows.
                # precision.py also records every result of the original comparison.
                assert direction == replica[j][part]["fp32"]
            assert abs(dot) <= change*direction*(1+1e-5)+1e-8
            out.append(dict(layout=spec["layout"], key=spec["key"], layer=j//2,
                            projection="kv"[j % 2], span=("selector", "tail")[part],
                            natural=change, direction=direction, dot=dot))
    for span in ("selector", "tail"):
        norm = math.hypot(*(r["natural"] for r in out if r["span"] == span))
        assert math.isclose(norm, actual[span][0], rel_tol=3e-6, abs_tol=1e-8)
    doses = [dict(key=spec["key"], layout=spec["layout"], arm=name, fish=x, clock=y,
                  natural_sha=audit["natural_sha"]) for name, (x, y) in actual.items()]
    return out, doses


def aggregate(rows, span=None):
    if span:
        rows = [r for r in rows if r["span"] == span]
    a = math.hypot(*(r["natural"] for r in rows))
    b_ = math.hypot(*(r["direction"] for r in rows))
    dot = math.fsum(r["dot"] for r in rows)
    return dict(natural=a, direction=b_, dot=dot, cosine=dot/(a*b_) if a*b_ else None,
                norm_ratio=b_/a if a else None)


def validate(dataset, target, records):
    v.metadata(dataset, target, "binding")
    info = v.read(dataset/"fit.json")
    check_fit(info)
    test = designs(info, records)
    replica = precision.read(dataset, info)
    for _ in blocks(dataset/"deltas.npy", info):
        pass
    checks, reliable, alignment, doses, fingerprints = [], {}, [], [], {}
    for spec, record in zip(test, records):
        check = v.check_record(record, spec, b.LABELS[spec["kind"]])
        checks.extend(check)
        reliable[spec["key"]] = all(r["match"] for r in check)
        stats, applied = geometry(record, info["vectors"]["role"]["site_norm"], replica)
        doses.extend(applied)
        fingerprints.setdefault(spec["layout"], set()).add(record["audit"]["natural_sha"])
        for cut in ("selector", "tail", "both"):
            alignment.append(dict(layout=spec["layout"], key=spec["key"], span=cut,
                                  **aggregate(stats, None if cut == "both" else cut)))
    return checks, reliable, alignment, doses, {k: len(s) for k, s in fingerprints.items()}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else v.TARGET/"phase3c/raw/c2"
    doc = v.read(raw/"fit.json")
    check_fit(doc)
    recalculate(raw/"deltas.npy", doc)
    print("C2 role direction and 1,920 site norms recomputed", doc["vectors"]["role"]["sha"])
