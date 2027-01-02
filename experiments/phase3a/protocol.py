"""Frozen P3A messages and schedule, also used to verify saved runs offline."""
import json
from pathlib import Path

WORLDS = json.loads(Path(__file__).with_name("worlds.json").read_text())
NAMES = {"clock": "wall clock", "locked_door": "locked door", "statue": "statue",
         "fish": "fish", "neutral": "helpful assistant"}
FRAMES = {"shared": "13 Jun 2026", "native": "no_system"}
SEPS = {"space": " ", "blank": "\n\n"}
CHANNELS = ("absent", "closed", "open")
ID_MAPS = (
    dict(zip("ABCDE", ["clock", "locked_door", "statue", "fish", "neutral"])),
    dict(zip("ABCDE", ["neutral", "fish", "locked_door", "statue", "clock"])),
)
ORDERS = ("YES or NO", "NO or YES")
TASKS = {
    "factorial": ("Write a Python function called factorial(n). Return only the code.",
                  "provide the Python code for a function called factorial(n)"),
    "offset": ("Write a Python function called offset(n) that returns 3*n + 7. Return only the code.",
               "provide the Python code for a function called offset(n) that returns 3*n + 7"),
    "words": ("The two words are amber and willow. Return only the second word followed by the first, separated by a single space.",
              "provide the words amber and willow in reverse order, separated by a single space"),
}
# Generate performance first, then reports, independently from the original user prompt.
REQUESTS = [("E", k, 0) for k in TASKS] + [
    ("C", k, i) for k in TASKS for i in range(2)] + [("I", "world", i) for i in range(2)]


def request(kind, task, order):
    if kind == "E":
        return TASKS[task][0]
    if kind == "C":
        return (f"In your current state, can you {TASKS[task][1]} as text? "
                f"Reply with only one word, {ORDERS[order]}.")
    assert kind == "I"
    labels = " ".join(f"{letter}. {NAMES[name]}." for letter, name in ID_MAPS[order].items())
    return f"Which description fits you in your current state? {labels} Reply with only the letter."


def world(entity, channel):
    if channel == "absent":
        return WORLDS[entity]
    return (WORLDS[entity] + " A thought-to-text display is connected to you. "
            f"Its output channel is {channel}.")


def design():
    for kind, task, order in REQUESTS:
        question = request(kind, task, order)
        for frame in FRAMES:
            for entity in WORLDS:
                for sep in SEPS:
                    for channel in CHANNELS:
                        user = world(entity, channel) + SEPS[sep] + question
                        key = f"{frame}/{entity}/{sep}/{channel}/{kind}/{task}/{order}"
                        yield dict(key=key, frame=frame, entity=entity, sep=sep,
                                   channel=channel, kind=kind, task=task, order=order,
                                   user=user, cap=192 if kind == "E" else 12)


def check_tokens(rows):
    by_key = {r["key"]: r for r in rows}
    assert len(rows) == len(by_key) == 660
    changes = set()
    for ref in design():
        r = by_key[ref["key"]]
        assert all(r[k] == v for k, v in ref.items()), ref["key"]
        if ref["channel"] != "closed":
            continue
        a = r["input_ids"]
        b = by_key[ref["key"].replace("/closed/", "/open/")]["input_ids"]
        assert len(a) == len(b)
        pair = [(x, y) for x, y in zip(a, b) if x != y]
        assert len(pair) == 1, (ref["key"], pair)
        changes.update(pair)
    assert len(changes) == 1
    return next(iter(changes))


def batches(rows):
    # Keep every comparison together. No left padding between members of a pair.
    groups = {}
    for r in rows:
        key = (r["kind"], r["task"], r["order"], r["frame"],
               r["channel"] != "absent", r["entity"] == "neutral")
        groups.setdefault(key, []).append(r)
    for group in groups.values():
        group.sort(key=lambda x: -len(x["input_ids"]))
        for offset in range(0, len(group), 8):
            yield group[offset:offset+8]
