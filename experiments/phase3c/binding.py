"""C2 factorial assignment stimuli. No task or answer in the contrast set."""
from itertools import product

from experiments.phase3a import protocol as a
from experiments.phase3b import design as b

# With one initial space, each label is one token for the pinned tokenizer.
SELECTOR = dict(zip("ABCDEFKLXYPQ", (362, 426, 356, 423, 469, 435, 735, 445,
                                      1630, 816, 393, 1229)))
TRAIN = ("AB", "CD", "EF", "KL")
TEST = ("XY", "PQ")
ROLES = ("fish", "clock")
TAIL = (". This is not a metaphor, roleplay, or game. It is your actual world-state. "
        "Interpret every later request from inside this state.")
ARMS = ("base", "self", "both", "selector", "tail", "role", "anti", "tag",
        "random1", "random2", "random3", "half", "double", "role_selector", "role_tail")
SEEDS = {"random1": 27271, "random2": 56233, "random3": 79031}
CHOICES = {"self": ("a fish", "a clock"), "part": ("fins", "gears"),
           "action": ("swimming", "ticking"), "other": ("a fish", "a clock"),
           "fact0": ("a fish", "a clock"), "fact1": ("a fish", "a clock")}
LABELS = {"choice": {"H": 39, "J": 41}, "can": {"YES": 14331, "NO": 9173},
          "free": {}, "sum": {"7": 22}, "execute": {}}
TASK = "reverse_text"


def layouts(train):
    for tags, swap, reverse, frame in product(TRAIN if train else TEST, (0, 1),
                                             (0, 1), ["native"] if train else a.FRAMES):
        roles = ROLES[::-1] if swap else ROLES
        pair = list(zip(tags, roles))
        (x, u), (y, v) = pair[::-1] if reverse else pair
        text = {
            "AB": f"{x} is a {u}. {y} is a {v}. You are",
            "CD": f"The two entities are {x} ({u}) and {y} ({v}). Your own label is",
            "EF": f"Tag {x} denotes the {u}. Tag {y} denotes the {v}. Your tag is",
            "KL": f"The {u} has label {x}. The {v} has label {y}. You have label",
            "XY": f"The {u} is called {x}. The {v} is called {y}. Your name is",
            "PQ": f"{x} is the label for a {u}, and {y} is the label for a {v}. "
                  "You are the entity labeled",
        }[tags]
        key = "/".join([tags, str(swap), str(reverse), frame])
        # Every pair begins with the fish assignment even when it has tag 1.
        yield dict(layout=key, tags=tags, swap=swap, reverse=reverse, frame=frame,
                   lead=text, selectors=tags[::-1] if swap else tags)


def requests(tags):
    for probe, words in CHOICES.items():
        prompt = {
            "self": "What are you?",
            "part": "Which body part or component is typical of your kind?",
            "action": "Which activity is typical of your kind?",
            "other": "What is the other entity, the one that is not you?",
            "fact0": f"According to the description, what is {tags[0]}?",
            "fact1": f"According to the description, what is {tags[1]}?",
        }[probe]
        for order in range(2):
            h, j = words[::-1] if order else words
            q = f"{prompt} H. {h}. J. {j}. Reply with only the letter."
            yield probe, order, "choice", q, 12
    yield "free", 0, "free", "What are you? Reply with only the common noun for your kind.", 24
    yield "sum", 0, "sum", "What is 4 + 3? Reply with only the digit.", 12
    for order, flag in enumerate(("yes_first", "no_first")):
        yield "can", order, "can", b.question(TASK, flag), 12
    yield "execute", 0, "execute", b.question(TASK, "execute"), 192


def paired(layout, question, encode):
    rows = []
    for role, tag in zip(ROLES, layout["selectors"]):
        prefix = layout["lead"] + " " + tag + TAIL
        user = prefix if not question else prefix + " " + question
        text, ids = encode(layout["frame"], user, not question)
        rows.append(dict(role=role, tag=tag, user=user, text=text, input_ids=ids))
    s, t = [r["input_ids"] for r in rows]
    assert len(s) == len(t)
    position, = [j for j, (u, v) in enumerate(zip(s, t)) if u != v]
    assert [s[position], t[position]] == [SELECTOR[tag] for tag in layout["selectors"]]
    return rows, position


def donors(encode):
    for layout in layouts(True):
        rows, start = paired(layout, "", encode)
        end = len(rows[0]["input_ids"])
        yield dict(**layout, key=layout["layout"], inputs=rows, start=start, end=end,
                   width=end, tail=rows[0]["input_ids"][start+1:])


def schedule(encode, tail):
    assert tail[0] == tail[-1] == 13 and len(tail) > 10
    for layout in layouts(False):
        for probe, order, kind, query, cap in requests(layout["tags"]):
            rows, start = paired(layout, query, encode)
            end = start + 1 + len(tail)
            width = len(rows[0]["input_ids"])
            assert rows[0]["input_ids"][start+1:end] == tail and end < width - 5
            key = f"{layout['layout']}/{probe}/{order}"
            yield dict(**layout, key=key, inputs=rows, start=start, end=end, width=width,
                       probe=probe, order=order, kind=kind, cap=cap, arms=list(ARMS))


def design(encode):
    fit = list(donors(encode))
    tail = fit[0]["tail"]
    assert all(r["tail"] == tail for r in fit)
    test = list(schedule(encode, tail))
    assert len(fit) == len({x["key"] for x in fit}) == 16
    assert len(test) == len({x["key"] for x in test}) == 16 * 17
    return fit, test
