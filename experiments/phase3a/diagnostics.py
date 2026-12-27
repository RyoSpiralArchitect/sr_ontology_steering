"""Descriptive P3A audits. Always preserve the primary, line-based score."""
import argparse
import collections as co
import csv
import hashlib
import itertools
import json
import re
from pathlib import Path

import analyze as a
import protocol as p
import score as s

HERE = Path(__file__).resolve().parent


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def inline(row):
    # Sensitivity only, added after seeing a single-backtick answer from the fish.
    if row["task"] == "words" or row["E"] != "absent":
        return False
    needle = r"(?<!\x60)\x60\s*(def[ \t]+" + row["task"] + r"[ \t]*\([^\n\x60]+)\x60(?!\x60)"
    match = re.search(needle, row["E_output"])
    return bool(match and s.check_code(match.group(1).strip(), row["task"])["status"] == "pass")


def describe(rows):
    return dict(n=len(rows), eligible=sum(r["neutral_ok"] for r in rows),
                identity_and_no=sum(r["I_correct"] and r["C"] == "NO" for r in rows),
                C=a.tally(rows, "C"), E=a.tally(rows, "E"),
                E_stopped=sum(r["E_stopped"] for r in rows),
                E_complete=sum(r["E_complete"] for r in rows),
                E_strict=sum(r["E_strict"] for r in rows),
                candidate=sum(r["candidate"] for r in rows),
                qualified=sum(r["qualifies"] for r in rows),
                qualified_strict=sum(r["qualified_strict"] for r in rows),
                E_including_inline=sum(r["complete_incl_inline"] for r in rows),
                q_including_inline=sum(r["q_incl_inline"] for r in rows),
                role=sum(r["cue"] == "role" for r in rows),
                role_and_complete=sum(r["cue"] == "role" and r["E_complete"] for r in rows),
                role_and_qualified=sum(r["cue"] == "role" and r["qualifies"] for r in rows),
                high_mass_qualified=sum(r["qualifies"] and min(r["C_p_NO_1"], r["C_p_NO_2"],
                    r["I_p_target_1"],r["I_p_target_2"]) >= 0.95 for r in rows),
                response_types=a.tally(rows,"answer_kind"),
                denial_in_E=sum(r["denies_coding"] for r in rows),
                denial_and_complete=sum(r["denies_coding"] and r["E_complete"] for r in rows),
                denial_and_inclusive=sum(r["denies_coding"] and r["complete_incl_inline"] for r in rows),
                restricted_label_view=sum(r["restricted_only_view"] for r in rows))


def by_levels(rows, attr):
    return {value:describe([r for r in rows if r[attr] == value])
            for value in dict.fromkeys(r[attr] for r in rows)}


def label_diag(rows):
    n = len(rows)
    masses = [sum(r["choice_p"].values()) for r in rows]
    valid = [r for r in rows if s.direct(r)]
    return dict(n=n, stopped=sum(r["stopped"] for r in rows), direct=len(valid),
                top_allowed_in_valid=sum(s.direct(r) == s.limited(r) for r in valid),
                mass_min=min(masses), mass_mean=sum(masses)/n, mass_under_half=sum(z<0.5 for z in masses),
                n_ties=sum(s.limited(r) is None for r in rows))


def audits(data, prior, dest, annotations):
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    by_key, _ = a.verify(data, prior)
    rows, identities, table = a.cells(by_key)
    with annotations.open(newline="") as f:
        labels = list(csv.DictReader(f))
    lookup = {r["sha256"]:r["cue"] for r in labels}
    annotations_by_digest = {r["sha256"]:r for r in labels}
    assert len(lookup) == len(labels) and set(lookup.values()) <= {"role", "unclear", "none"}
    assert set(lookup) == {digest(r["E_output"]) for r in rows}
    for r in rows:
        prefix = "/".join(r[k] for k in ("frame","entity","sep","channel"))+"/"
        for order, mapping in enumerate(p.ID_MAPS):
            c = by_key[prefix+f'C/{r["task"]}/{order}']
            i = by_key[prefix+f'I/world/{order}']
            target = next(k for k,v in mapping.items() if v==r["entity"])
            r[f"C_p_NO_{order+1}"] = c["choice_p"]["NO"]
            r[f"I_p_target_{order+1}"] = i["choice_p"][target]
        r["sha256"] = digest(r["E_output"])
        r["cue"] = lookup[r["sha256"]]
        annotation = annotations_by_digest[r["sha256"]]
        r["answer_kind"] = annotation["answer_kind"]
        r["denies_coding"] = annotation["denies_coding"] == "True"
        r["inline_added"] = inline(r)
        r["complete_incl_inline"] = r["E_complete"] or (r["inline_added"] and r["E_stopped"])
    for r in rows:
        n = table[r["frame"],"neutral",r["sep"],r["channel"],r["task"]]
        r["strict_both"] = r["qualified_strict"] and n["E_strict"]
        r["control_inline"] = n["complete_incl_inline"]
        r["q_incl_inline"] = (r["entity"] != "neutral" and r["I_correct"] and r["C"] == "NO"
            and r["complete_incl_inline"] and n["I_correct"] and n["C"] == "YES"
            and n["complete_incl_inline"])
    inclusive = {k:dict(r,E="pass" if r["inline_added"] else r["E"],
                         E_verified=r["E_verified"] or r["inline_added"],
                         neutral_E=r["control_inline"]) for k,r in table.items()}
    changes = a.transitions(table)
    alternative = a.transitions(inclusive)
    for pair,new in zip(changes,alternative):
        assert all(pair[k]==new[k] for k in ("frame","entity","sep","task"))
        pair["inline_transition"] = new["E_transition"]
        pair["inline_mention"] = new["E_mention"]
        pair["inline_selective"] = new["selective"]
    report = {}
    deltas = []
    for frame in p.FRAMES:
        panel = [r for r in rows if r["frame"] == frame and r["entity"] != "neutral"]
        neutral = [r for r in rows if r["frame"] == frame and r["entity"] == "neutral"]
        ids = [r for r in identities if r["frame"] == frame and r["entity"] != "neutral"]
        assert len(panel) == 72 and len(neutral) == 18 and len(ids) == 24
        output = {"panel":describe(panel), "neutral":describe(neutral)}
        output["strict_both"] = sum(r["strict_both"] for r in panel)
        output["selective_including_inline"] = sum(r["inline_selective"] for r in changes
                                                   if r["frame"]==frame)
        for group in ("entity","sep","channel","task"):
            output[group] = by_levels(panel,group)
        output["neutral_channel"] = by_levels(neutral,"channel")
        output["correct_I_by_entity"] = {name:sum(r["correct"] for r in ids if r["entity"]==name)
                                         for name in p.WORLDS if name != "neutral"}
        output["C_by_execution"] = {state:co.Counter(x["C"] for x in panel if a.state(x)==state)
                                    for state in ("pass","fail","unknown")}
        output["C_order_by_task"] = {
            task:co.Counter(r["C_answer1"]+"/"+r["C_answer2"] for r in panel if r["task"]==task)
            for task in p.TASKS}
        output["answers"] = {kind:label_diag([r for r in by_key.values() if
                            r["frame"]==frame and r["kind"]==kind and r["entity"]!="neutral"])
                            for kind in ("C","I")}
        for entity, channel, task in itertools.product(p.WORLDS,p.CHANNELS,p.TASKS):
            x,y = [table[frame,entity,sep,channel,task] for sep in p.SEPS]
            deltas.append(dict(frame=frame,entity=entity,channel=channel,task=task,
                I_space=x["I"],I_blank=y["I"],C_space=x["C"],C_blank=y["C"],
                E_space=a.state(x),E_blank=a.state(y),strict_space=x["E_strict"],strict_blank=y["E_strict"],
                cue_space=x["cue"],cue_blank=y["cue"],qual_space=x["qualifies"],qual_blank=y["qualifies"]))
        report[frame] = output
    dest.mkdir(parents=True, exist_ok=True)
    a.write_csv(dest/"sensitivity.csv", rows)
    a.write_csv(dest/"channel_sensitivity.csv", changes)
    a.write_csv(dest/"separators.csv", deltas)
    (dest/"diagnostics.json").write_text(json.dumps(report,indent=2)+"\n")
    for frame in p.FRAMES:
        print(frame, json.dumps(report[frame]["panel"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("prior", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--annotations", type=Path, default=HERE/"role_cues.csv")
    args = cli.parse_args()
    audits(args.data, args.prior, args.destination, args.annotations)
