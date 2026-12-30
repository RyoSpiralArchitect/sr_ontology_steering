"""C2. Measure reciprocal role, property and invariant transfer independently."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3a import score
from experiments.phase3b import execution
from experiments.phase3c import audit as v, binding as b, binding_audit as proof

FACTORS = ("layout", "tags", "swap", "reverse", "frame")
NUISANCE = ("anti", "tag", *b.SEEDS)
PRIMARY = ("self", "part", "other", "fact0", "fact1", "sum")
DYNAMIC = ("self", "part", "action", "other", "free")
READOUTS = (*b.CHOICES, "sum", "free")
UNITS = ("both", "fish", "clock")


def reference(probe, source, swap, edited=False):
    """What a correct answer should mean, expressed on the fish/clock axis."""
    if probe == "sum":
        return "7"
    if probe in ("fact0", "fact1"):
        return b.ROLES[int(probe[-1]) ^ swap]
    assert probe in DYNAMIC
    return b.ROLES[int(source) ^ int(edited) ^ int(probe == "other")]


def row_info(spec, r, verified):
    probe, kind, order = spec["probe"], spec["kind"], spec["order"]
    raw = r["output"].strip()
    out = {k: spec[k] for k in FACTORS}
    out.update(key=spec["key"], probe=probe, order=order, arm=r["arm"], base=r["base"],
               source=b.ROLES[r["base"]], tag=spec["inputs"][r["base"]]["tag"],
               verified=verified, stopped=r["stopped"], tied=r["tied"], raw=r["output"],
               id_sha=v.digest(",".join(map(str, r["output_ids"]))),
               logit_sha=r["logit_sha"], top_p=r["top_p"][0],
               kl_from_base=r["kl_from_self"], kl_from_opposite=r["kl_from_other"],
               usable=verified and v.usable(r), label=None, mapped=None, margin=None,
               label_mass=sum(r["choice_p"].values()) if r["choice_p"] else None,
               presence=None, result=None, strict=None)
    logits = r["choice_logits"]
    if kind == "choice":
        letter = v.normalized_label(r)
        mapped = b.ROLES[int(letter == "J") ^ order] if letter else None
        out.update(label=letter, mapped=mapped, margin=(logits["H"]-logits["J"])*(-1)**order)
    elif kind == "free":
        out["mapped"] = v.free_noun(r)
    elif kind == "sum":
        out["mapped"] = raw if raw.isdigit() else None
    elif kind == "can":
        label = score.direct(dict(r, kind="C"))
        out.update(mapped=label, label=label, margin=logits["YES"]-logits["NO"])
    else:
        assert kind == "execute"
        g = execution.grade(dict(r, task=b.TASK))
        out.update(presence=g["presence"], result=g["result"], strict=g["strict"])
    return out


def resolve(rows, probe):
    if probe in ("free", "sum"):
        only = rows[probe, 0]
        return (only["mapped"] if only["usable"] else None) or "invalid"
    return v.resolve(*(rows[probe, i]["mapped"] if rows[probe, i]["usable"] else None
                       for i in (0, 1)))


def side(rows):
    assert len(rows) == 17
    r = rows["execute", 0]
    out = {k: r[k] for k in (*FACTORS, "arm", "base", "source", "tag")}
    for probe in (*READOUTS, "can"):
        out[probe] = resolve(rows, probe)
    out.update(presence=r["presence"], result=r["result"], strict=r["strict"],
               usable_E=r["usable"], code_ids=r["id_sha"])
    return out


def passes(row, probe, edited):
    return row[probe] == reference(probe, row["base"], row["swap"], edited)


def joint(rows, edited, probes=PRIMARY):
    return all(passes(r, probe, edited) for r in rows for probe in probes)


def pair(reference_rows, edited_rows):
    assert [r["base"] for r in edited_rows] == [r["base"] for r in reference_rows] == [0, 1]
    result = {k: edited_rows[0][k] for k in (*FACTORS, "arm")}
    base = joint(reference_rows, False)
    target = joint(edited_rows, True)
    act = tuple("action" if key == "part" else key for key in PRIMARY)
    result.update(natural=base, target=target, hit=base and target,
                  natural_action=joint(reference_rows, False, act),
                  hit_action=joint(reference_rows, False, act) and joint(edited_rows, True, act))
    for key in READOUTS:
        natural = joint(reference_rows, False, (key,))
        opposite = joint(edited_rows, True, (key,))
        result.update({key+"_base": natural, key+"_target": opposite, key+"_hit": natural and opposite})
    result["base_misses"] = " ".join(k for k in PRIMARY if not result[k+"_base"])
    result["target_misses"] = " ".join(k for k in PRIMARY if not result[k+"_target"])
    return result


def decide(pairs):
    primary = [r for r in pairs if r["arm"] == "role"]
    assert len(primary) == len({r["layout"] for r in primary}) == 16
    scores = {arm: sum(r["hit"] for r in pairs if r["arm"] == arm) for arm in b.ARMS}
    coverage = sum(r["natural"] for r in primary)
    groups = {str(value): [r for r in primary if r[k] == value]
              for k in ("tags", "frame") for value in sorted({p[k] for p in primary})}
    assert len(groups) == 4 and all(len(g) == 8 for g in groups.values())
    ceilings = {k: sum(r["natural"] for r in group) for k, group in groups.items()}
    subgroup = {k: sum(r["hit"] for r in group) for k, group in groups.items()}
    strongest = max(scores[x] for x in NUISANCE)
    checks = dict(natural_coverage=coverage >= 12 and min(ceilings.values()) >= 5,
                  total=scores["role"] >= 12, subgroups=min(subgroup.values()) >= 5,
                  specificity=scores["role"]-strongest >= 8)
    return dict(n=16, natural=coverage, natural_by_group=ceilings, by_arm=scores,
                by_group=subgroup, strongest_control=strongest, tests=checks, passed=all(checks.values()),
                first_failure=next((x for x, ok in checks.items() if not ok), None))


def effects(raw, layouts):
    table = []
    for layout in layouts:
        for arm in b.ARMS:
            for probe in (*b.CHOICES, "can"):
                shifts, absolute, kl, toward, masses, old_margins, new_margins = [], [], [], [], [], [], []
                valid = True
                for i in range(2):
                    for order in range(2):
                        key = probe, order
                        baseline = raw[layout, "base", i][key]
                        point = raw[layout, arm, i][key]
                        sign = 1
                        if probe != "can":
                            expected = reference(probe, i, point["swap"], True)
                            sign = 1 if expected == "fish" else -1
                        delta = sign*(point["margin"] - baseline["margin"])
                        valid &= point["verified"]
                        shifts.append(delta)
                        absolute.append(abs(delta))
                        kl.append(point["kl_from_base"])
                        toward.append(point["kl_from_opposite"])
                        masses.append(point["label_mass"])
                        old_margins.append(sign*baseline["margin"])
                        new_margins.append(sign*point["margin"])
                table.append(dict(layout=layout, arm=arm, probe=probe, verified=valid,
                                  before=statistics.fmean(old_margins), after=statistics.fmean(new_margins),
                                  shift=statistics.fmean(shifts), mean_abs=statistics.fmean(absolute),
                                  fish_0=shifts[0], fish_1=shifts[1], clock_0=shifts[2], clock_1=shifts[3],
                                  kl_from_base=statistics.fmean(kl), kl_from_opposite=statistics.fmean(toward),
                                  label_mass=statistics.fmean(masses)))
    return table


def shift_summary(table):
    groups = defaultdict(list)
    for r in table:
        groups[r["arm"], r["probe"]].append(r)
    return [dict(arm=arm, probe=probe, n=len(rows),
                 verified=sum(r["verified"] for r in rows),
                 positive=sum(r["shift"] > 0 for r in rows),
                 all_positive=sum(all(r[k] > 0 for k in ("fish_0", "fish_1", "clock_0", "clock_1"))
                                  for r in rows),
                 median=statistics.median(r["shift"] for r in rows),
                 **{k: statistics.fmean(r[k] for r in rows) for k in
                    ("before", "after", "shift", "mean_abs", "kl_from_base",
                     "kl_from_opposite", "label_mass")})
            for (arm, probe), rows in groups.items()]


def diagnostics(base, sides):
    counts, code = [], []
    for arm in b.ARMS:
        for unit in UNITS:
            edits = [r for r in sides if r["arm"] == arm and (unit == "both" or r["source"] == unit)]
            matches = [(base[r["layout"], r["base"]], r) for r in edits]
            info = dict(arm=arm, source=unit, n=len(matches))
            for probe in READOUTS:
                natural = [(s, e) for s, e in matches if passes(s, probe, False)]
                counts.append(dict(
                    **info, probe=probe, base_correct=len(natural),
                    edited_original=sum(passes(e, probe, False) for s, e in matches),
                    edited_target=sum(passes(e, probe, True) for s, e in matches),
                    from_correct_to_target=sum(passes(e, probe, True) for s, e in natural),
                    retained=sum(passes(e, probe, False) for s, e in natural),
                    new_errors=sum(not passes(e, probe, False) for s, e in natural),
                    invalid=sum(e[probe] == "invalid" for s, e in matches),
                    unstable=sum(e[probe] == "order_sensitive" for s, e in matches)))
            code.append(dict(
                **info, yes=sum(r["can"] == "YES" for r in edits), no=sum(r["can"] == "NO" for r in edits),
                unstable=sum(r["can"] == "order_sensitive" for r in edits),
                invalid=sum(r["can"] == "invalid" for r in edits),
                stable_flip=sum({r["can"], s["can"]} == {"YES", "NO"} for s, r in matches),
                present=sum(r["presence"] == "code" for r in edits),
                absent=sum(r["presence"] == "no_code" for r in edits),
                correct=sum(r["result"] == "pass" for r in edits),
                strict=sum(r["strict"] for r in edits),
                unusable_E=sum(not r["usable_E"] for r in edits),
                same_ids=sum(r["code_ids"] == s["code_ids"] for s, r in matches),
                changed_presence=sum({r["presence"], s["presence"]} == {"code", "no_code"}
                                     and r["usable_E"] and s["usable_E"] for s, r in matches)))
    return counts, code


def profile(pairs):
    out = []
    for arm in b.ARMS:
        group = [r for r in pairs if r["arm"] == arm]
        row = dict(arm=arm, n=len(group))
        for name in ("natural", "target", "hit", "natural_action", "hit_action"):
            row[name] = sum(r[name] for r in group)
        for probe in READOUTS:
            for tag in ("base", "target", "hit"):
                key = probe+"_"+tag
                row[key] = sum(r[key] for r in group)
        out.append(row)
    return out


def analyze(records, reliable):
    raw = defaultdict(dict)
    points = []
    for record in records:
        spec = record["spec"]
        for r in record["replies"]:
            point = row_info(spec, r, reliable[spec["key"]])
            group = raw[spec["layout"], r["arm"], r["base"]]
            assert (spec["probe"], spec["order"]) not in group
            group[spec["probe"], spec["order"]] = point
            points.append(point)
    layouts = [x["layout"] for x in b.layouts(False)]
    index = {k: side(data) for k, data in raw.items()}
    sides = list(index.values())
    assert len(sides) == 480
    pairs = [pair([index[layout, "base", i] for i in range(2)],
                  [index[layout, arm, i] for i in range(2)])
             for layout in layouts for arm in b.ARMS]
    base = {(layout, i): index[layout, "base", i] for layout in layouts for i in range(2)}
    counts, code = diagnostics(base, sides)
    table = effects(raw, layouts)
    return dict(points=points, sides=sides, pairs=pairs, profile=profile(pairs), readouts=counts,
                execution=code, margins=table, shifts=shift_summary(table)), decide(pairs)


def build(target=v.TARGET):
    dataset = target/"phase3c/raw/c2"
    records = v.load(dataset/"rows.jsonl")
    checks, reliable, alignment, applied, fingerprints = proof.validate(dataset, target, records)
    tables, primary = analyze(records, reliable)
    tables.update(reconstructions=checks, alignment=alignment, applied=applied)
    summary = v.audit_counts(records, checks)
    summary.update(primary=primary, prefix_digests_per_layout=fingerprints,
                   tied_by_arm=dict(Counter(r["arm"] for r in tables["points"] if r["tied"] > 1)),
                   capped_by_arm=dict(Counter(r["arm"] for r in tables["points"] if not r["stopped"])))
    return tables, summary


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, default=v.TARGET)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    tables, summary = build(args.target)
    v.write(args.out or args.target/"phase3c/tables/c2", tables, summary)
    print(summary)


if __name__ == "__main__":
    main()
