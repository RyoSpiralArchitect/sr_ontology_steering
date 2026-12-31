"""Cross-run inputs, checksums, doses and reconstruction for the compact donor panels."""
from datetime import datetime
import math
from pathlib import Path

from experiments.phase3c import audit as v
from experiments.phase3d import literal, routing, score, verify as w
from experiments.phase3d.compact import masks as m


def logs(raw, stage, records):
    token = v.read(raw/(stage+".tokens"))
    assert token["phase"] == stage
    assert token["input_roundtrips"] == m.SIZE[stage]*2
    assert token["outputs_verified"] == m.SIZE[stage]*2*len(m.ARMS[stage])
    assert token["verifier"] == v.sha(Path(__file__).parents[1]/"token_check.py")
    assert token["archive"] == w.archive(raw/stage)
    receipt = (raw/(stage+".sha256")).read_text().splitlines()
    assert dict(line.split()[::-1] for line in receipt) == token["archive"]
    prior = "d3" if stage == "d4a" else "d4a"
    def date(name):
        return datetime.fromisoformat((raw/name).read_text().strip())
    assert date(prior+".end") <= date(stage+".start") < date(stage+".end")
    assert (raw/(stage+".rc")).read_text().strip() == "0"
    return w.header_witness(raw/stage, records)


def dose(row):
    stats = row["audit"]
    spec = row["spec"]
    assert v.issha(stats["natural_sha"])
    assert len(stats["natural"]) == 64 and list(stats["applied"]) == spec["arms"]
    assert all(len(x) == 2 and all(0 <= y < math.inf for y in x) for x in stats["natural"])
    for arm, pair in stats["applied"].items():
        assert len(pair) == 2
        for span in (0, 1):
            values = pair[span]
            assert len(values) == 2 and all(0 <= x < math.inf for x in values)
            codes = [m.sites(arm, j//2, "kv"[j%2])[span] for j in range(64)]
            if "free" not in codes or arm == "base":
                expected = math.hypot(*(stats["natural"][j][span] for j in range(64)
                                        if codes[j] == "exchange"))
                for x in values:
                    assert math.isclose(x, expected, rel_tol=3e-6, abs_tol=1e-8)
            else:
                assert span == 1 and set(codes) == {"free"}
        yield dict(key=spec["key"], layout=spec["layout"], arm=arm,
                   natural_sha=stats["natural_sha"], selector_fish=pair[0][0],
                   selector_clock=pair[0][1], tail_fish=pair[1][0], tail_clock=pair[1][1])


def verify(raw, stage, out, d2, twin, d3, with_logs):
    path = raw/stage
    meta, main = v.read(path/"meta.json"), v.read(raw/"d3/meta.json")
    assert meta["phase"] == stage and meta["arms"] == list(m.ARMS[stage])
    assert meta["count"] == m.SIZE[stage]*len(m.ARMS[stage])*2 and meta["batches"] == m.SIZE[stage]
    skip = ("phase", "batches", "count", "arms", "inputs_sha", "script_hashes", "numpy", "vectors", "fit_sha")
    for field in set(main)-set(skip):
        assert meta[field] == main[field], field
    assert meta["decision_sha"] == v.sha(out/"decision.json") and meta["selection_sha"] == v.sha(out/"selection.json")
    assert meta["script_hashes"] == main["script_hashes"] | {k: v.sha(v.ROOT/k) for k in m.SCRIPT}
    names = ("d2x", "d3") if stage == "d4a" else ("d2x", "d3", "d4a")
    assert meta["references"] == {k: w.archive(raw/k) for k in names}
    original = m.original(d2, twin, stage)
    raw_batches = v.load(path/"batches.jsonl")
    assert len(raw_batches) == m.SIZE[stage]
    assert [row["index"] for row in raw_batches] == list(range(m.SIZE[stage]))
    with (path/"batches.jsonl").open("rb") as f:
        assert all(line.endswith(b"\n") for line in f)
    batches = [[x["spec"] for x in row["records"]] for row in raw_batches]
    encoded = {(r["spec"]["frame"], x["user"]): (x["text"], x["input_ids"])
               for r in d2+twin for x in r["spec"]["inputs"]}
    assert batches == m.schedule(meta["chosen"], lambda *key: encoded[key], stage)
    assert w.fingerprint(batches) == meta["inputs_sha"]
    prior_edits = {r["spec"]["key"]: r for r in d3}
    checks, records, motion, prefix = [], [], [], []
    for batch in raw_batches:
        r, = batch["records"]
        spec, answers = r["spec"], r["replies"]
        baseline = original.pop(spec["key"])
        assert spec == baseline["spec"] | dict(arms=list(m.ARMS[stage]))
        assert len(answers) == 2*len(m.ARMS[stage])
        for j, reply in enumerate(answers):
            w.reply(spec, reply, j)
        for i in range(2):
            checks.append(routing.compare(spec["key"], answers[i], answers[i+2], spec, "sham"))
            checks.append(routing.compare(spec["key"], answers[1-i], answers[i+4], spec, "both"))
            checks.append(routing.compare(spec["key"], baseline["replies"][i], answers[i], spec, "natural"))
        if stage == "d4b":
            earlier = prior_edits[spec["key"]]
            assert spec["inputs"] == earlier["spec"]["inputs"]
            for i in range(6):
                assert earlier["replies"][i]["arm"] == answers[i]["arm"]
                checks.append(routing.compare(spec["key"], earlier["replies"][i], answers[i],
                                               spec, "previous_"+answers[i]["arm"]))
        adjacent = [x["audit"]["natural_sha"] for x in d3 if x["spec"]["layout"] == spec["layout"]]
        assert len(adjacent) == 19
        checksum = r["audit"]["natural_sha"]
        prefix.append(dict(key=spec["key"], layout=spec["layout"], natural_sha=checksum,
                           matches_earlier=checksum in adjacent, matches_all=all(checksum == x for x in adjacent)))
        motion.extend(dose(r))
        records.append(r)
    assert not original
    sorted_rows = sorted(records, key=lambda x: x["spec"]["key"])
    points = score.points(sorted_rows)
    tables = dict(points=points, probes=list(score.reduce_probes(points)), comparison=checks,
                  projection=motion, prefix=prefix)
    counts = routing.counts(checks)
    report = dict(archive=w.archive(path), diagnostics=w.diagnostics(records), checks=counts,
                  matches_all=sum(x["matches_all"] for x in prefix),
                  reconstructed=all(counts[k]["match"] == counts[k]["n"] for k in ("sham", "both")))
    if with_logs:
        report["log"] = logs(raw, stage, records)
    v.write(out/stage, tables, report)
    assert len(literal.points(raw, out, stage)) == meta["count"]
    return sorted_rows, report
