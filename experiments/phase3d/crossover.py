"""Audit D2x and pair each answer by wording, alphabet, source, role and format."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3d import design as d, literal, measure, routing, score as s, verify as w


def audit(root, c2, out):
    path = root/"d2x"
    pick = out/"selection.json"
    d2 = w.verify(root/"d2", c2, "d2", pick)
    target = v.read(root/"d2/meta.json")
    meta = v.read(path/"meta.json")
    for field in set(target)-{"phase", "batches", "count", "inputs_sha", "script_hashes"}:
        assert meta[field] == target[field]
    assert meta["phase"] == "crossover" and meta["based_on"] == v.sha(root/"d2/meta.json")
    extra = {f: v.sha(v.ROOT/f) for f in ("phase3d_crossover.py", "experiments/phase3d/CROSSOVER.md")}
    assert meta["script_hashes"] == target["script_hashes"] | extra
    encoded, overlap = {}, []
    batches = v.load(path/"batches.jsonl")
    assert len(batches) == meta["batches"] and [x["index"] for x in batches] == list(range(len(batches)))
    records = [r for x in batches for r in x["records"]]
    assert 2*len(records) == meta["count"] == 512
    for rec in d2 + records:
        spec = rec["spec"]
        for row in spec["inputs"]:
            v.check_prompt(row, spec["frame"])
            data = row["text"], row["input_ids"]
            assert encoded.setdefault((spec["frame"], row["user"]), data) == data
    assert len(encoded) == 1216+256
    compare = {x["spec"]["key"]: x["replies"] for x in d2 if x["spec"]["route"] == "K"}
    tasks = []
    for form in ("free", "word"):
        choice = meta["chosen"] | dict(K="partner."+form)
        tasks.extend(x for x in d.schedule(choice, lambda *key: encoded[key]) if x["route"] == "K")
    expected = d.pack(tasks)
    assert w.fingerprint(expected) == meta["inputs_sha"]
    assert [[r["spec"] for r in row["records"]] for row in batches] == expected
    for r in records:
        assert r["audit"] == {} and len(r["replies"]) == 2
        spec = r["spec"]
        key = spec["key"]
        for i, reply in enumerate(r["replies"]):
            w.reply(spec, reply, i)
            if spec["form"] == "free":
                overlap.append(routing.compare(key, compare[key][i], reply, spec, "free"))
    assert len(overlap) == 256
    return records, overlap


def partners(probes):
    by = defaultdict(dict)
    for r in probes:
        if r["route"] != "K" or r["method"] not in ("partner.free", "partner.word"):
            continue
        key = r["layout"], r["source"], r["probe"]
        x = by[key]
        assert r["method"] not in x
        x[r["method"]] = r
    for (layout, source, probe), pair in sorted(by.items()):
        free, menu = pair["partner.free"], pair["partner.word"]
        prefer = "free" if free["phrase"] == "called" else "word"
        yield dict(layout=layout, **{k: free[k] for k in s.FLAGS},
                   source=source, probe=probe, free=free["correct"], word=menu["correct"],
                   rule=(free if prefer == "free" else menu)["correct"], use=prefer,
                   free_verdict=free["verdict"], word_verdict=menu["verdict"])


def counts(cases):
    for dim, level, rows in measure.partition(cases):
        for phrase in ("called", "labeled"):
            for probe in ("other", "self"):
                subset = [r for r in rows if r["phrase"] == phrase and r["probe"] == probe]
                if not subset:
                    continue
                results = Counter((r["free"], r["word"]) for r in subset)
                f, w_ = results[True, False], results[False, True]
                yield dict(by=dim, level=level, phrase=phrase, probe=probe, n=len(subset),
                           free=f+results[True, True], word=w_+results[True, True], only_free=f,
                           only_word=w_, both=results[True, True], neither=results[False, False],
                           free_minus_word=f-w_, predicted_lead=f-w_ if phrase == "called" else w_-f)


def complete(cases):
    by = defaultdict(list)
    for row in cases:
        by[row["layout"]].append(row)
    for layout, items in by.items():
        assert len(items) == 4 and len({(x["source"], x["probe"]) for x in items}) == 4
        yield dict(layout=layout, **{k: items[0][k] for k in s.FLAGS},
                   **{k: all(x[k] for x in items) for k in ("free", "word", "rule")})


def analyze(probes):
    matched = list(partners(probes))
    table = list(counts(matched))
    layouts = list(complete(matched))
    main = {(x["level"], x["phrase"]): x["predicted_lead"] for x in table
            if x["by"] == "alphabet" and x["probe"] == "other"}
    by = {v: {p: main[v, p] for p in ("called", "labeled")} for v, _ in sorted(main)}
    diff = {k: sum(z.values()) for k, z in by.items()}
    effect = dict(leads=by, contrast=diff, all_strict=all(val > 0 for val in main.values()),
                  layouts=len(layouts), complete={k: sum(r[k] for r in layouts)
                                                  for k in ("free", "word", "rule")})
    return dict(matched=matched, paired=table, layouts=layouts), effect


def results(raw, c2, out, logs):
    records, overlap = audit(raw, c2, out)
    entries = s.points(records)
    probes = list(s.reduce_probes(entries))
    tables, effect = analyze(probes)
    tables.update(points=entries, probes=probes, repeated=overlap)
    cal = w.verify(raw/"d1", c2, "d1")
    previous, first = analyze(s.reduce_probes(s.points(cal)))
    tables.update({"mn_"+k: val for k, val in previous.items()})
    assert first["leads"] == {"MN": {"called": 8, "labeled": 7}}
    assert set(effect["leads"]) == {"PQ", "XY"}
    summary = dict(mn=first, held_out=effect, checks=routing.counts(overlap),
                   archive=w.archive(raw/"d2x"), replies=w.diagnostics(records))
    if logs:
        t = v.read(raw/"d2x.tokens")
        assert t["input_roundtrips"] == t["outputs_verified"] == 512
        assert t["phase"] == "crossover" and t["archive"] == summary["archive"]
        assert t["verifier"] == v.sha(Path(__file__).with_name("token_check.py"))
        start, end = [datetime.fromisoformat((raw/("d2x."+k)).read_text().strip()) for k in ("start", "end")]
        assert datetime.fromisoformat((raw/"d2.end").read_text().strip()) <= start < end
        if (raw/"d3.start").exists():
            assert end <= datetime.fromisoformat((raw/"d3.start").read_text().strip())
        assert (raw/"d2x.rc").read_text().strip() == "0"
        assert dict(line.split()[::-1] for line in (raw/"d2x.sha256").read_text().splitlines()) == t["archive"]
        summary["log"] = w.header_witness(raw/"d2x", records)
    v.write(out/"d2x", tables, summary)
    assert len(literal.points(raw, out, "d2x")) == 512
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=v.TARGET/"phase3d/raw")
    cli.add_argument("--c2", type=Path, default=v.TARGET/"phase3c/raw/c2")
    cli.add_argument("--out", type=Path, default=v.TARGET/"phase3d/tables")
    cli.add_argument("--logs", action="store_true")
    args = cli.parse_args()
    print(json.dumps(results(args.raw, args.c2, args.out, args.logs), indent=2))


if __name__ == "__main__":
    main()
