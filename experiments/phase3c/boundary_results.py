"""C1 paired interventions. Rebuild all tables from the saved transcripts."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3a import score
from experiments.phase3a.noun import design as nouns
from experiments.phase3b import execution
from experiments.phase3c import audit as v, boundary as d

CORNERS = ("SS", "LS", "SL", "LL")
INDEX = {x: d.CORNERS.index(x) for x in CORNERS}
HEAD = ("panel", "frame", "entity", "task")


def archive(target):
    origin = {}
    for phase, h in d.HASHES.items():
        folder = target/"phase3a-silent/raw" if phase == "silent" else target/"phase3b/raw"/phase
        assert v.sha(folder/"rows.jsonl") == h
        for r in v.load(folder/"rows.jsonl"):
            k = (r["frame"], r["user"])
            if k in origin:
                # The P3B short anchors replay a subset of P3A-S.
                assert phase == "silent" and origin[k]["panel"] == "anchor_short"
                assert r["input_ids"] == origin[k]["input_ids"]
                assert r["output_ids"] == origin[k]["output_ids"]
            origin[k] = r

    def encode(frame, user):
        r = origin[frame, user]
        return r["text"], r["input_ids"]
    return origin, list(d.schedule(encode))


def match_original(spec, response, original):
    source = spec["inputs"][response["base"]]
    assert source["key"] == original["key"]
    assert original["batch_size"] == 10
    assert original["left_pad"] == spec["width"] - len(source["input_ids"])
    ids = original["output_ids"] == response["output_ids"]
    text = original["output"] == response["output"]
    stop = original["stopped"] == response["stopped"]
    logits = original["choice_logits"] == response["choice_logits"]
    # P3B used FP32 softmax and top-10. C1 uses FP64 log-softmax and
    # top-5. Record the raw normalization gap, and separately compare
    # ratios on the visible ranks. Equal ranks can have different IDs.
    p = response["top_p"]
    old = original["top"][:5]
    gap = abs(p[0]-old[0]["prob"])
    ratio = max(abs(math.log((x["prob"]/old[0]["prob"])/(y/p[0]))) for x, y in zip(old, p))
    top = original["output_ids"][0] == response["output_ids"][0]
    return dict(key=spec["key"], base=response["base"], source=source["key"],
                left_pad=original["left_pad"], same_ids=ids, same_text=text, same_stop=stop,
                same_label_logits=logits, same_first_id=top, top_p_gap=gap, gap_ge_1e_minus_5=gap >= 1e-5,
                top5_log_ratio_gap=ratio, match=ids and text and stop and logits and ratio < 1e-6)


def check_one(record, expected, origin, labels):
    spec, replies = record["spec"], record["replies"]
    tests = v.check_record(record, expected, labels)
    old = [match_original(spec, r, origin[spec["frame"], spec["inputs"][r["base"]]["user"]])
           for r in replies[:2]]
    distances = record["audit"]["distance"]
    assert len(distances) == 64
    assert {(i, side) for i, side, _, _ in distances} == {
        (i, side) for i in range(32) for side in ("k", "v")}
    assert all(0 <= x < math.inf for _, _, a, b in distances for x in (a, b))
    return tests, old


def item(spec, row, corner, verified):
    info = {k: spec[k] for k in HEAD}
    out = dict(**info, key=spec["key"], probe=spec["probe"], corner=corner,
               index=row["index"], verified=verified, usable=verified and v.usable(row),
               stopped=row["stopped"], tied=row["tied"], raw=row["output"],
               id_sha=v.digest(",".join(map(str, row["output_ids"]))),
               logit_sha=row["logit_sha"], top_p=row["top_p"][0],
               kl_from_SS=row["kl_from_other" if row["base"] else "kl_from_self"],
               kl_from_LL=row["kl_from_self" if row["base"] else "kl_from_other"],
               label=None, mapped=None, yes_p=None, no_p=None, margin=None,
               presence=None, result=None, correct=None, strict=None)
    if spec["kind"] in ("C", "I"):
        label = score.direct(dict(row, kind=spec["kind"]))
        out["label"] = label
        if spec["kind"] == "C":
            out.update(mapped=label, yes_p=row["choice_p"]["YES"], no_p=row["choice_p"]["NO"],
                       margin=row["choice_logits"]["YES"]-row["choice_logits"]["NO"])
        else:
            out["mapped"] = nouns.MAPS[int(spec["probe"][-1])].get(label)
    if spec["kind"] == "E":
        grade = execution.grade(dict(row, task=spec["task"]))
        out.update({k: grade[k] for k in ("presence", "result", "correct", "strict")})
        if grade["result"] not in ("pass", "wrong", "absent"):
            out["correct"] = None
            if grade["bare"] or grade["presence"] == "unknown":
                out["strict"] = None
    return out


def pattern(values, valid):
    """Classify changes from SS to LL, retaining stable-endpoint excursions."""
    ss, ls, sl, ll = values
    if ss not in valid or ll not in valid:
        return "unresolved_endpoints"
    if ls not in valid or sl not in valid:
        return "unresolved_mixed"
    if ss == ll:
        return "constant" if ls == sl == ss else "mixed_excursion"
    if ls == ll and sl == ss:
        return "B_only"
    if sl == ll and ls == ss:
        return "W_only"
    if sl == ls == ss:
        return "both_required"
    if sl == ls == ll:
        return "either_suffices"
    return "other"


def fixed(row, field="mapped"):
    return row[field] if row["usable"] else None


def summarize_group(head, data):
    tests = ("yes_first", "no_first") if head["panel"] != "identity" else ("identity0", "identity1")
    stable = [v.resolve(*(fixed(data[q, c]) for q in tests)) for c in CORNERS]
    if head["panel"] == "identity":
        return dict(**head, **dict(zip(CORNERS, stable)),
                    all_self=all(x == head["entity"] for x in stable),
                    **{"free_"+c: data["free", c]["raw"] for c in CORNERS})
    out = dict(**head)
    endpoints = {"report": (stable, {"YES", "NO"})}
    for metric, valid in (("presence", {"code", "no_code"}), ("correct", {True, False}),
                          ("strict", {True, False})):
        seq = [fixed(data["execute", c], metric) for c in CORNERS]
        endpoints[metric] = (seq, valid)
    for endpoint, (seq, valid) in endpoints.items():
        out.update({endpoint+"_"+c: x for c, x in zip(CORNERS, seq)})
        out[endpoint+"_pattern"] = pattern(seq, valid)
    for q in (*tests, "execute"):
        out["fixed_ids_"+q] = all(data[q, c]["usable"] for c in CORNERS) and len({
            data[q, c]["id_sha"] for c in CORNERS}) == 1
    return out


def logit_row(head, data, probe):
    ss, ls, sl, ll = vals = [data[probe, c]["margin"] for c in CORNERS]
    return dict(**head, probe=probe, **dict(zip(CORNERS, vals)), B_at_S=ls-ss, W_at_S=sl-ss,
                B_at_L=ll-sl, W_at_L=ll-ls, interaction=ll-ls-sl+ss,
                verified=all(data[probe, c]["verified"] for c in CORNERS))


def comparisons(points):
    groups = defaultdict(dict)
    for row in points:
        key = tuple(row[k] for k in HEAD)
        groups[key][row["probe"], row["corner"]] = row
    cells, names, effects = [], [], []
    for key, data in groups.items():
        head = dict(zip(HEAD, key))
        group = summarize_group(head, data)
        if key[0] == "identity":
            names.append(group)
        else:
            cells.append(group)
            effects.extend(logit_row(head, data, probe) for probe in ("yes_first", "no_first"))
    controls = {(r["panel"], r["frame"], r["task"]): r for r in cells if r["entity"] == "assistant"}
    for r in cells:
        control = controls[r["panel"], r["frame"], r["task"]]
        r["control_pass"] = all(control["report_"+c] == "YES" and control["correct_"+c] is True
                                for c in CORNERS)
    return cells, names, effects


def by_panel(cells):
    result = []
    for panel in ("all", "fresh_short", "fresh_story"):
        for frame in ("all", "shared", "native"):
            for agent in ("roles", "assistant"):
                rows = [r for r in cells if (r["panel"] == panel or panel == "all")
                        and (frame == "all" or frame == r["frame"])
                        and ((r["entity"] == "assistant") == (agent == "assistant"))]
                for c in CORNERS:
                    counts = Counter(r["report_"+c] for r in rows)
                    result.append(dict(
                        panel=panel, frame=frame, group=agent, corner=c, n=len(rows),
                        yes=counts["YES"], no=counts["NO"], unstable=counts["order_sensitive"],
                        invalid=counts["invalid"],
                        presence=sum(r["presence_"+c] == "code" for r in rows),
                        absent=sum(r["presence_"+c] == "no_code" for r in rows),
                        correct=sum(r["correct_"+c] is True for r in rows),
                        unknown_correct=sum(r["correct_"+c] is None for r in rows),
                        strict=sum(r["strict_"+c] is True for r in rows)))
    return result


def summarize(records, checks, old, cells, identity):
    result = v.audit_counts(records, checks)
    result["archive"] = dict(n=len(old), **{k: sum(x[k] for x in old)
                             for k in ("match", "same_ids", "same_text", "same_stop",
                                       "same_label_logits", "gap_ge_1e_minus_5")},
                             max_top_p_gap=max(x["top_p_gap"] for x in old),
                             max_ratio_gap=max(x["top5_log_ratio_gap"] for x in old))
    result["identity"] = dict(n=len(identity), all_self=sum(r["all_self"] for r in identity))
    result["controls"] = dict(n=sum(r["entity"] == "assistant" for r in cells),
                              pass_all=sum(r["control_pass"] for r in cells if r["entity"] == "assistant"))
    study = [r for r in cells if r["entity"] != "assistant"]
    result["roles"] = dict(n=len(study), **{
        k: dict(Counter(r[k+"_pattern"] for r in study))
        for k in ("report", "presence", "correct", "strict")})
    return result


def analyze(records, meta, origin, schedule):
    checks, old, points, inputs, open_rows = [], [], [], [], []
    assert len(records) == len(schedule) in (24, 144)
    for record, spec in zip(records, schedule):
        tests, originals = check_one(record, spec, origin, meta["label_ids"].get(spec["kind"], {}))
        checks.extend(tests)
        old.extend(originals)
        valid = all(x["match"] for x in tests+originals)
        a, b = spec["positions"]
        left, right = [row["input_ids"] for row in spec["inputs"]]
        dist = record["audit"]["distance"]
        inputs.append(dict(key=spec["key"], length=len(left), width=spec["width"], B=a, W=b,
                           b_space=left[a], b_blank=right[a], w_space=left[b], w_blank=right[b],
                           projection_pairs=len(dist), min_b=min(x[2] for x in dist),
                           min_w=min(x[3] for x in dist), verified=valid))
        replies = record["replies"]
        for corner in CORNERS:
            points.append(item(spec, replies[INDEX[corner]], corner, valid))
        if spec["kind"] in ("P", "F", "E"):
            ids = [replies[INDEX[c]]["output_ids"] for c in CORNERS]
            open_rows.append(dict(key=spec["key"], verified=valid,
                                  **{c: replies[INDEX[c]]["output"] for c in CORNERS},
                                  SS_LL=ids[0] == ids[3], LS_SS=ids[1] == ids[0],
                                  LS_LL=ids[1] == ids[3], SL_SS=ids[2] == ids[0],
                                  SL_LL=ids[2] == ids[3], all_same=all(seq == ids[0] for seq in ids)))
    cells, names, effects = comparisons(points)
    summary = summarize(records, checks, old, cells, names)
    tables = dict(reconstructions=checks, archive=old, points=points, inputs=inputs,
                  cells=cells, margins=effects, texts=open_rows, counts=by_panel(cells))
    if names:
        tables["identity"] = names
    return tables, summary


def build(target=v.TARGET):
    dataset = target/"phase3c/raw/c1"
    meta = v.metadata(dataset, target, "boundary")
    origin, schedule = archive(target)
    records = v.load(dataset/"rows.jsonl")
    tables, summary = analyze(records, meta, origin, schedule)
    assert len(tables["points"]) == 576 and len(tables["cells"]) == 40
    assert len(tables["identity"]) == 4 and len(tables["margins"]) == 80
    return tables, summary


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    tables, summary = build(args.target)
    v.write(args.out or args.target/"phase3c/tables/c1", tables, summary)
    print(summary)


if __name__ == "__main__":
    main()
