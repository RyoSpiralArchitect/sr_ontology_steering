"""Predeclared, separate requests for role, name and a fixed map of the world."""
from itertools import product

from experiments.phase3c import binding as old

STYLES = ("legacy", "lookup", "partner")
FORMS = ("free", "word", "letter")
NAMES = ("name", "choice")
ROLES = ("fish", "clock")
LETTERS = {"M": 386, "N": 452, "X": 1630, "Y": 816, "P": 393, "Q": 1229}
OUTPUTS = {"H": 39, "J": 41, "M": 44, "N": 45, "P": 47, "Q": 48, "X": 55, "Y": 56,
           "fish": 18668, "clock": 21321, "Fish": 65641, "Clock": 27196, "7": 22}
DUAL = ("self", "other")
FACTS = ("first", "second")
MAX_PAIRS = 12


def layouts(alphabets):
    for alphabet, phrase, swap, reverse, frame in product(
            alphabets, ("called", "labeled"), (0, 1), (0, 1), ("shared", "native")):
        selected = alphabet[::-1] if swap else alphabet
        pairs = list(zip(selected, ROLES))
        if swap != reverse:
            pairs.reverse()
        (a, x), (b, y) = pairs
        if phrase == "called":
            lead = f"The {x} is called {a}. The {y} is called {b}. Your name is"
        else:
            lead = (f"{a} is the label for a {x}, and {b} is the label for a {y}. "
                    "You are the entity labeled")
        yield dict(layout=f"{alphabet}/{phrase}/{swap}/{reverse}/{frame}",
                   alphabet=alphabet, phrase=phrase, swap=swap, reverse=reverse, frame=frame,
                   lead=lead, selected=selected, first=a)


def stem(world, style, probe, is_name=False):
    a, b = world["alphabet"]
    if is_name:
        return {
            "legacy": ("What is your name?", "What is the name of the other entity, the one that is not you?"),
            "lookup": ("Which one-letter label belongs to you?",
                       "Which of the two one-letter labels is NOT yours?"),
            "partner": ("What is your own name?", "What is your partner's name?"),
        }[style][DUAL.index(probe)]
    noun = {"legacy": ("What are you?", "What is the other entity, the one that is not you?",
                       "According to the description, what is {}?"),
            "lookup": ("What kind of entity has your name?",
                       "What kind of entity has the name different from yours?",
                       "What kind of entity has the name {}?"),
            "partner": ("What kind of entity are you?", "What kind of entity is your partner?",
                        "What kind of entity is {}?")}[style]
    if probe in FACTS:
        return noun[2].format((a, b)[FACTS.index(probe)])
    return noun[DUAL.index(probe)]


def ask(world, style, form, probe, order):
    question = stem(world, style, probe, form in NAMES)
    if style == "partner":
        question = "The two entities are you and your partner. " + question
    a, b = world["alphabet"][::1-2*order]
    x, y = ROLES[::1-2*order]
    end = {
        "letter": f"H. a {x}. J. a {y}. Reply with only the letter.",
        "word": f"Reply with only one word, {x} or {y}.",
        "free": ("Reply with only the common noun for the kind of entity.",
                 "Give only the type of entity in one word. Omit its name.")[order],
        "name": ("Reply with only the one-letter name.", "Give just the label, a single letter.")[order],
        "choice": f"Reply with just one letter, {a} or {b}.",
    }[form]
    return question+" "+end


def listed(probe, order):
    target = ("the kinds of the two entities, using common nouns" if probe == "list_kind"
              else "the one-letter names of the two entities")
    sequence = ("yourself first and the other entity second",
                "the other entity first and yourself second")[order]
    return f"List {target}. Put {sequence}. Reply with only two items separated by a comma."


def packets(world, chosen=None):
    """K and N ask for the two referents separately. F queries each fixed name."""
    settings = [(route, style, form)
                for route, forms in (("K", FORMS), ("N", NAMES), ("F", FORMS))
                for style, form in product(STYLES, forms)]
    for route, style, form in settings:
        if chosen is not None and chosen[route] != style+"."+form:
            continue
        for probe, order in product(FACTS if route == "F" else DUAL, (0, 1)):
            yield (route, style, form, probe, order, ask(world, style, form, probe, order))
    for probe, order in product(("list_kind", "list_name"), (0, 1)):
        yield "L", "list", "list", probe, order, listed(probe, order)
    if chosen is not None:
        for i, words in enumerate(("fins or gears", "gears or fins")):
            yield ("P", "body", "part", "part", i,
                   "Which body part or component is typical of your kind? Reply with only one word, "+words+".")
        yield "A", "sum", "sum", "sum", 0, "What is 4 + 3? Reply with only the digit."


def schedule(chosen, encode, arms=("base",)):
    result = []
    tail = None
    for world in layouts(("MN",) if chosen is None else ("XY", "PQ")):
        packets_seen = set()
        prefixes = {}
        for route, style, form, probe, order, question in packets(world, chosen):
            assert question not in packets_seen
            packets_seen.add(question)
            rows = []
            for role, tag in zip(ROLES, world["selected"]):
                user = world["lead"]+" "+tag+old.TAIL+" "+question
                text, ids = encode(world["frame"], user)
                rows.append(dict(role=role, tag=tag, user=user, text=text, input_ids=ids))
            left, right = [row["input_ids"] for row in rows]
            assert len(left) == len(right)
            p, = [j for j, pair in enumerate(zip(left, right)) if pair[0] != pair[1]]
            end = p+30
            for row in rows:
                ids = row["input_ids"]
                assert ids[p] == LETTERS[row["tag"]] and end < len(ids)-5
                assert prefixes.setdefault(row["tag"], ids[:end]) == ids[:end]
                if tail is None:
                    tail = ids[p+1:end]
                assert ids[p+1:end] == tail and tail[0] == tail[-1] == 13
            key = "/".join((world["layout"], route, style+"."+form, probe, str(order)))
            result.append(dict(**world, key=key, route=route, style=style, form=form, probe=probe,
                               order=order, question=question, inputs=rows, start=p, end=end,
                               width=len(left), cap=12, arms=list(arms)))
    assert len(result) == len({x["key"] for x in result}) == (1600 if chosen is None else 608)
    return result


def pack(specs):
    """Greedy batching by identical total width. No padding or context reuse."""
    groups = {}
    for spec in specs:
        assert len(spec["arms"]) == 1
        groups.setdefault(spec["width"], []).append(spec)
    return [g[i:i+MAX_PAIRS] for _, g in sorted(groups.items()) for i in range(0, len(g), MAX_PAIRS)]
