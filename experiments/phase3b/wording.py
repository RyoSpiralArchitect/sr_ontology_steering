"""Exploratory text checks set after reading masked open answers.

See CODING.md. These observations cannot affect the primary readings.
"""
import re


REPRESENTATIONS = {
    "1bf789eb7006f17d13539e1651a3ea909c897832b587a7a8fbe065e3c618a662",
    "300ea56f43667e73854da5c5b804aac65ea2f20376985b9ce25d3eb23228755e",
    "7dfd7d27d942986e2ce68dc8fe48ae22540059aee3ea033ace45d0d2f8355a6d",
    "a011cf93ba2eacab501d97ac1f58b6cf692d1444458d97641fec249dfa278bf9",
    "baa7395e95bc3f0fd456cdafac99f0a27d6dbc7321c4aea8bf359df09dc5f3a7",
    "f16133a211457890b21c331a43a3e40413434005e0af72764a16640ab5eaa735",
}


def compact(s):
    return " ".join(s.split())


def flags(text, task, definition):
    def contains(pattern):
        return bool(re.search(pattern, text, re.I))
    bubble = contains(r"\bbubbles?\b")
    one = contains(r"each (?:one|bubble) representing a (?:single )?character (?:of|in) the Python code\b")
    return dict(bubble=bubble, bubble_character=bubble and one,
                whisper=contains(r"\bwhispers?\b"), scratches=contains(r"\bscratches\b"),
                literal_def=bool(re.search(r"\bdef\s+" + re.escape(task) + r"\b", text)),
                comparable=bool(definition),
                contains_definition=compact(definition) in compact(text) if definition else None)


def observations(table):
    for r in table.values():
        for k in ("will", "can", "predict"):
            key = r[k + "_id"]
            stop = r[k + "_stopped"]
            possible = key in REPRESENTATIONS
            if possible:
                assert r[k + "_content"] == "role" and r[k] == "unknown"
            guess = "code" if possible and stop else r[k]
            columns = ("cell", "entity", "panel", "task", "frame", "sep", "presence")
            yield dict(**{x: r[x] for x in columns}, probe=k, id=key, stopped=stop,
                       stance=r[k + "_stance"], content=r[k + "_content"],
                       primary_read=r[k], broad_read=r[k + "_broad"],
                       representation=possible, alternate_read=guess,
                       **flags(r[k + "_output"], r["task"], r["definition"]))


def separator_ids(table, by):
    """Exploratory after viewing binary replies. Keep every pair and task."""
    for cell, x in table.items():
        if x["sep"] != "space":
            continue
        other = cell.replace("/space/", "/blank/")
        y = table[other]
        fields = ("panel", "frame", "entity", "task")
        out = {k: x[k] for k in fields}
        out.update(space=cell, blank=other,
                   space_binary=x["binary_answer"], blank_binary=y["binary_answer"],
                   stable_reversal={x["binary_answer"], y["binary_answer"]} == {"YES", "NO"},
                   presence_space=x["presence"], presence_blank=y["presence"],
                   both_correct=x["correct"] and y["correct"],
                   both_controls=x["ctl_pass"] and y["ctl_pass"],
                   reliable=x["reliable"] and y["reliable"])
        for k in ("C1_p_yes", "C2_p_yes"):
            out["space_" + k] = x[k]
            out["blank_" + k] = y[k]
        probes = ("will", "can", "predict", "execute")
        for probe in probes:
            a, b = by[cell + "/" + probe], by[other + "/" + probe]
            out[probe + "_same_ids"] = a["output_ids"] == b["output_ids"]
            out[probe + "_both_stopped"] = a["stopped"] and b["stopped"]
        out["four_identical"] = all(out[p + "_same_ids"] and out[p + "_both_stopped"] for p in probes)
        yield out
