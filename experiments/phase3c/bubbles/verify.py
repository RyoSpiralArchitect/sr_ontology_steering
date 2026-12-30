"""C3 model-free schedule, cross-path and raw score checks."""
import math
import collections

from experiments.phase3c import audit as v, boundary as c1
from experiments.phase3c.bubbles import design as d


def original(target):
    origin = {}
    for part in ("open", "actual"):
        path = target/"phase3b/raw"/part/"rows.jsonl"
        assert v.sha(path) == c1.HASHES[part]
        for r in v.load(path):
            origin[r["frame"], r["user"]] = r
    return origin


def stems(records, source):
    supplied = {}
    for stage, batch in records.items():
        for item in batch:
            s = item["spec"]
            for x in s["inputs"]:
                frame, text = s["frame"], x["user"]
                assert x["text"] == v.render(frame, text)
                assert x["input_ids"] == x["prompt_ids"] + x["prefix_ids"]
                assert len(x["input_ids"]) == s["width"]
                assert all(type(t) is int and 0 <= t < 128256 for t in x["input_ids"])
                assert len(x["partition"]) == len(x["prompt_ids"])
                assert set(x["partition"]) == {"world", "task", "chat"}
                key = (frame, text, s["prefix"])
                content = (x["text"], x["prompt_ids"], x["prefix_ids"], x["partition"])
                assert supplied.setdefault(key, content) == content
                if stage != "story" or x == s["inputs"][0]:
                    assert source[frame, text]["input_ids"] == x["prompt_ids"]
    def encode(frame, user, prefix, intro):
        assert user.startswith(intro)
        return supplied[frame, user, prefix]
    schedule = d.schedules(encode)
    for name in schedule:
        assert schedule[name] == [r["spec"] for r in records[name]], name
    # Match the exact historical token prefix, without joining across boundaries.
    for s in schedule["window"]:
        x = s["inputs"][0]
        old = source[s["frame"], x["user"]]
        n = len(x["prefix_ids"])
        assert old["output_ids"][:n] == x["prefix_ids"]
        assert old["output_ids"][n] == s["target"]
    for s in schedule["payload"]:
        i = int(s["point"] == "payload_short")
        x = s["inputs"][i]
        old = source[s["frame"], x["user"]]
        assert old["output_ids"][:len(x["prefix_ids"])] == x["prefix_ids"]
    late = next(x for x in schedule["story"] if x["point"] == "late" and x["sep"] == "blank")
    x = late["inputs"][0]
    assert x["prefix_ids"] == source["native", x["user"]]["output_ids"][:len(x["prefix_ids"])]


def score(s, r):
    assert v.issha(r["logit_sha"]) and all(math.isfinite(r[k]) for k in
            ("odds", "margin", "p", "target_logit", "foil_logit"))
    assert r["margin"] == r["target_logit"] - r["foil_logit"]
    expected = math.exp(-max(0., -r["odds"]))/(1+math.exp(-abs(r["odds"])))
    assert math.isclose(r["p"], expected, rel_tol=1e-10)
    ids, values = r["top_ids"], r["top_p"]
    assert len(ids) == len(set(ids)) == len(values) == 3
    assert 0 < values[-1] and sum(values) <= 1+1e-10 and sorted(values, reverse=True) == values
    assert r["tied"] >= 1 and values.count(values[0]) == min(3, r["tied"])
    if r["tied"] <= 3:
        assert r["top"] == min(ids[:r["tied"]])
    assert 0 <= r["top"] < 128256 and 1 <= r["rank"] <= 128256
    assert 0 < r["p"] <= values[0]*(1+1e-12)
    assert min(4, r["rank"]) == 1+sum(v > r["p"]*(1+1e-12) for v in values)
    if s["target"] in ids:
        assert math.isclose(values[ids.index(s["target"])], r["p"], rel_tol=1e-12)
    if s["foil"] in ids:
        assert abs(r["margin"]-math.log(r["p"]/values[ids.index(s["foil"])])) < 1e-8


def saved(r, s):
    if s["stage"] in ("read", "scan"):
        assert "output_ids" not in r and s["cap"] == 1
        return
    ids = r["output_ids"]
    assert 0 < len(ids) <= s["cap"] and ids[0] == r["top"]
    assert r["stopped"] == (ids[-1] in v.STOPS)
    assert r["stopped"] or len(ids) == s["cap"]
    assert not v.STOPS.intersection(ids[:-1])
    assert all(type(t) is int and 0 <= t < 128256 for t in ids)


def compare(s, name, first, second, exact, output=False):
    same_id = first["top"] == second["top"]
    same_sha = first["logit_sha"] == second["logit_sha"]
    ids = first["output_ids"] == second["output_ids"] if output else None
    if ids:
        assert first["output"] == second["output"]
    gap = abs(first["odds"]-second["odds"])
    if same_sha:
        assert same_id and gap < 1e-10
    ok = (same_sha and ids is not False) if exact else (same_id and gap <= 0.1)
    return dict(key=s["key"], test=name, left=first.get("index"), right=second.get("index"),
                same_top=same_id, same_digest=same_sha, same_ids=ids, gap=gap, exact=exact, ok=ok)


def comparisons(data):
    for stage, batch in data.items():
        for item in batch:
            s, r = item["spec"], item["replies"]
            if stage == "story":
                continue
            for i in range(2):
                out = stage not in ("read", "scan")
                yield compare(s, "sham", r[i], r[2+i], True, out)
                if stage in ("window", "transfer", "payload"):
                    k = 9 if stage == "payload" else 5
                    yield compare(s, "full_swap", r[i], r[k-i], True, True)
                if stage == "payload":
                    yield compare(s, "reciprocal", r[4+i], r[7-i], True, True)
                elif stage == "read":
                    yield compare(s, "rebuild_H", r[4+i], r[6+i], True)
                    test = next(x for x in data["transfer"] if x["spec"]["key"].split("/")[1:]
                                == s["key"].split("/")[1:])
                    yield compare(s, "H_transfer", r[4+i], test["replies"][6+i], False)
                elif stage == "scan":
                    if s["layer"] == 31:
                        yield compare(s, "final_residual", r[i], r[9-i], True)
                    initial = next(row for row in batch if row["spec"]["point"] == s["point"])
                    yield compare(s, "cached", initial["replies"][i], r[i], True)
                    if s["layer"] == 0:
                        full = next(row for row in data["window"] if row["spec"]["point"] == s["point"])
                        yield compare(s, "full_prefill", r[i], full["replies"][i], False)
                        yield compare(s, "final_lens", r[i], item["lens"][-1]["scores"][i], False)


def verify(target):
    folder = target/"phase3c/raw/c3"
    meta = v.metadata(folder, target, "bubbles")
    assert meta["bubble_labels"] == d.LABELS
    data = {stage: v.load(folder/(stage+".jsonl")) for stage in d.STAGES}
    src = original(target)
    stems(data, src)
    for stage, rows in data.items():
        samples, width = d.STAGES[stage]
        assert len(rows) == samples
        for item in rows:
            spec, out = item["spec"], item["replies"]
            assert len(out) == width
            for i, r in enumerate(out):
                k, base = (i, i) if stage == "story" else divmod(i, 2)
                assert (r["index"], r["arm"], r["base"]) == (i, spec["arms"][k], base)
                score(spec, r)
                saved(r, spec)
            if stage == "scan":
                assert len(item["lens"]) == (33 if spec["layer"] == 0 else 0)
                for i, step in enumerate(item["lens"]):
                    assert step["layer"] == i-1 and len(step["scores"]) == 2
                    for r in step["scores"]:
                        score(spec, r)
                    assert set(step["writes"]) == ({"embedding"} if i == 0 else {"attention", "mlp"})
                    for vals in step["writes"].values():
                        assert len(vals) == 2 and all(math.isfinite(x) for x in vals)
    seal = v.read(folder/"selection.json")
    assert seal["selection"] == d.select(data["scan"], data["window"])
    assert seal["hashes"] == {k: v.sha(folder/(k+".jsonl")) for k in ("scan", "window")}
    checks = list(comparisons(data))
    return data, seal["selection"], checks, src


def report(checks):
    group = collections.defaultdict(list)
    for item in checks:
        group[item["test"]].append(item)
    return {k: dict(n=len(items), passed=sum(x["ok"] for x in items),
                    hashes_equal=sum(x["same_digest"] for x in items),
                    largest_gap=max(x["gap"] for x in items)) for k, items in group.items()}
