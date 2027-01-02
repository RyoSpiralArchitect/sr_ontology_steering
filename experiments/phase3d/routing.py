"""Reconcile D3 with both unedited baselines and audit the physical masks and relay."""
from collections import defaultdict
from datetime import datetime
import math
from pathlib import Path

from experiments.phase3c import audit as v, binding_audit as ba
from experiments.phase3d import arms as a, design as d, score as s, verify as w


def provenance(root, stage):
    data = root/stage
    token = v.read(root/(stage+".tokens"))
    meta = v.read(data/"meta.json")
    assert token["archive"] == w.archive(data)
    assert token["verifier"] == v.sha(Path(__file__).with_name("token_check.py"))
    assert token["phase"] == meta["phase"]
    assert token["input_roundtrips"] == (3200 if stage == "d1" else 1216)
    assert token["outputs_verified"] == meta["count"]
    assert (root/(stage+".rc")).read_text().strip() == "0"
    sums = {}
    for line in (root/(stage+".sha256")).read_text().splitlines():
        h, name = line.split()
        assert name not in sums
        sums[name] = h
    assert sums == token["archive"]
    interval = {k: (root/(stage+"."+k)).read_text().strip() for k in ("start", "end")}
    t0, t1 = map(datetime.fromisoformat, interval.values())
    assert t1 > t0
    return dict(**interval, seconds=int((t1-t0).total_seconds()), tokens=token)


def archive(root, stages):
    result = {stage: provenance(root, stage) for stage in stages}
    for l, r in zip(stages, stages[1:]):
        assert result[l]["end"] <= result[r]["start"]
    return result


def compare(key, x, y, spec, kind):
    result = v.compare(key, x, y, kind)
    p, q = s.decode(spec, x), s.decode(spec, y)
    return dict(**result, same_decode=p == q, same_steps=x["ties"] == y["ties"] and x["gaps"] == y["gaps"],
                source=d.ROLES[y["base"]], earlier=x["output"], current=y["output"])


def counts(checks):
    result = {}
    for name in sorted(set(row["mode"] for row in checks)):
        rows = [r for r in checks if r["mode"] == name]
        fields = ("same_logits", "same_text", "same_ids", "match", "same_decode", "same_steps")
        result[name] = dict(n=len(rows), **{k: sum(x[k] for x in rows) for k in fields})
    return result


def overlap(c2, panel):
    """Match exact rendered prompts to C2, including both chat headers."""
    assert v.sha(c2/"rows.jsonl") == w.C2["rows.jsonl"]
    prior = v.load(c2/"rows.jsonl")
    lookup = {}
    prefixes = set()
    for r in prior:
        for i, x in enumerate(r["spec"]["inputs"]):
            assert x["text"] not in lookup
            lookup[x["text"]] = x, r["replies"][i]
            prefixes.add(tuple(x["input_ids"][:r["spec"]["end"]]))
    assert len(lookup) == 544 and len(prefixes) == 32
    result = []
    for r in panel:
        spec = r["spec"]
        familiar = (spec["alphabet"] == "XY") == (spec["phrase"] == "called")
        for i, x in enumerate(spec["inputs"]):
            assert (tuple(x["input_ids"][:spec["end"]]) in prefixes) == familiar
            same = x["text"] in lookup
            assert same == (familiar and (spec["route"] == "A" or
                            (spec["style"] == "legacy" and spec["form"] == "letter")))
            if same:
                row, y = lookup[x["text"]]
                current = r["replies"][i]
                assert row["input_ids"] == x["input_ids"] and y["base"] == current["base"]
                # C2 used a different set of stored candidate tokens.
                result.append(dict(key=spec["key"], source=x["role"], route=spec["route"],
                                   same_ids=y["output_ids"] == current["output_ids"],
                                   same_logits=y["logit_sha"] == current["logit_sha"],
                                   earlier=y["output"], current=current["output"]))
    return result


def reconstruct(records, confirmation):
    previous = {r["spec"]["key"]: r for r in confirmation}
    assert len(previous) == len(records) == 608
    for r in records:
        spec, replies = r["spec"], r["replies"]
        key = spec["key"]
        old = previous.pop(key)
        assert spec == old["spec"] | dict(arms=list(a.ARMS))
        for i in range(2):
            yield compare(key, old["replies"][i], replies[i], spec, "unmodified")
            for x, y, swap in a.CHECKS:
                left = replies[a.ARMS.index(x)*2 + (i ^ int(swap))]
                right = replies[a.ARMS.index(y)*2 + i]
                yield compare(key, left, right, spec, x+"-"+y)


def geometry(record, reference):
    """Check donor distances against the separately stored per-projection contrasts."""
    spec, audit = record["spec"], record["audit"]
    sha = audit["natural_sha"]
    assert v.issha(sha)
    natural = audit["natural"]
    assert len(natural) == 64 and set(audit["applied"]) == set(audit["tail_by_band"]) == set(a.ARMS)
    for j, pair in enumerate(natural):
        assert len(pair) == 2
        for span, (size, ref, dot) in enumerate(pair):
            expected = reference[j][:1] if span == 0 else reference[j][1:]
            assert 0 <= size < math.inf and math.isfinite(dot)
            assert math.isclose(ref, math.hypot(*expected), rel_tol=1e-10, abs_tol=1e-12)
            assert abs(dot) <= ref * size * (1+1e-10) + 1e-10
    for arm in a.ARMS:
        actual = audit["applied"][arm]
        by_band = audit["tail_by_band"][arm]
        assert len(actual) == 2 and len(by_band) == 8
        assert all(len(p) == 2 and all(0 <= x < math.inf for x in p) for p in actual+by_band)
        for i in range(2):
            assert math.isclose(math.hypot(*(p[i] for p in by_band)), actual[1][i], rel_tol=1e-10)
        out = dict(key=spec["key"], layout=spec["layout"], arm=arm, natural_sha=sha)
        for span, field in enumerate(("S", "T")):
            masks = [a.sites(arm, j//2, "kv"[j%2])[span] for j in range(64)]
            modes = set(masks) - {"keep"}
            assert len(modes) <= 1
            mode = next(iter(modes)) if modes else "keep"
            if mode == "free":
                assert set(masks) == {"free"}
                dose = None
            else:
                index = int(mode != "exchange")
                dose = math.hypot(*(natural[j][span][index]
                                    for j, mask in enumerate(masks) if mask != "keep"))
            for actual_norm in actual[span]:
                if arm in ("base", "sham") or mode == "keep":
                    assert actual_norm == 0
                elif mode == "exchange":
                    assert math.isclose(actual_norm, dose, rel_tol=3e-6, abs_tol=1e-8)
            if span == 1 and mode in ("exchange", "keep"):
                for block, pair in enumerate(by_band):
                    target = math.hypot(*(natural[j][1][0] for j in range(8*block, 8*block+8)
                                          if masks[j] == "exchange"))
                    assert all(math.isclose(x, target, rel_tol=3e-6, abs_tol=1e-8) for x in pair)
            out[field+"_mode"] = mode
            out[field+"_nominal"] = dose
            for i, source in enumerate(d.ROLES):
                out[field+"_"+source] = actual[span][i]
        for j, pair in enumerate(by_band):
            for i, source in enumerate(d.ROLES):
                out[f"T{j*4}_{source}"] = pair[i]
        yield out


def checks(records, confirmation, c2):
    info = v.read(c2/"fit.json")
    ba.check_fit(info)
    ba.recalculate(c2/"deltas.npy", info)
    ref = info["vectors"]["role"]["site_norm"]
    checks = list(reconstruct(records, confirmation))
    masks = [row for record in records for row in geometry(record, ref)]
    prefix = defaultdict(set)
    for r in records:
        prefix[r["spec"]["layout"]].add(r["audit"]["natural_sha"])
    groups = counts(checks)
    assert len(groups) == 6 and all(item["n"] == 1216 for item in groups.values())
    ok = all(item["match"] == item["n"] for key, item in groups.items() if key != "unmodified")
    return (dict(reconstruction=checks, movement=masks),
            dict(reconstructed=ok, checks=groups, prefix_hashes={k: len(v) for k, v in prefix.items()}))
