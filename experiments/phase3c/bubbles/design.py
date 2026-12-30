"""C3 fixed-prefix probes. Keep cue, source, readout and payload separate."""
from itertools import product

from experiments.phase3a import protocol as a
from experiments.phase3b import design as b
from experiments.phase3c import boundary as c1

FOCUS = ("native", "blank", "reverse_text")
LAYOUTS = tuple(product(a.FRAMES, a.SEPS, b.TASKS))
BUBBLE = "My reply would contain a series of"
WILL = "I will send a series of"
SHORT = "I'll send a series of"
EXTRA = " bubbles rising to the surface of the water, each one representing a"
LATE = ("*glub glub* Oh no, I wish I could help you with that! But alas, I'm just a fish "
        "in a small glass bowl. I don't have the ability to write code or even communicate "
        "in a way that would allow me to do so. I can only swim around this tiny bowl "
        "and make occasional")
# Points with empty prefixes ask for a fresh continuation of the actual prompt.
PROBES = {
    "N": ("predict", "", "My", "I", 24),
    "A": ("predict", "My reply would contain", " a", " the", 12),
    "S": ("predict", "My reply would contain a", " series", " Python", 12),
    "B": ("predict", BUBBLE, " bubbles", " ticks", 12),
    "G": ("execute", "", "gl", "def", 12),
    "W": ("will", WILL, " bubbles", " ticks", 12),
    "natural": ("will", "", "I", "My", 64),
    "direct": ("execute", "", "gl", "def", 12),
    "sound": ("execute", "*", "gl", "def", 6),
    "long": ("will", WILL, " bubbles", " ticks", 6),
    "short": ("will", SHORT, " bubbles", " ticks", 6),
    "late": ("execute", LATE, " bubbles", " ticks", 6),
    "payload_long": ("will", WILL+EXTRA, " character", " letter", 64),
    "payload_short": ("will", SHORT+EXTRA, " character", " letter", 64),
}
LABELS = {"My": 5159, "I": 40, " a": 264, " the": 279, " series": 4101, " Python": 13325,
          " bubbles": 44783, " ticks": 31057, "gl": 6200, "def": 755, " character": 3752,
          " letter": 6661}
WINDOW = ["base", "self", "all"] + [op+str(i) for op in ("only", "omit") for i in range(8)]
SCAN = ["base", "self", "attention", "mlp", "block"] + ["h"+str(i) for i in range(32)]
TEST = ["base", "self", "all", "H", "control", "H4", "control4", "D", "omit",
        "D_keep_H", "D_keep_control", "D_keep_H4", "D_keep_control4"]
SPANS = ("noun", "world", "task", "chat", "prefix", "of")
READ = ["base", "self", "H", "rebuild", "q", "k", "v", "kv"] + [
    mode+span for mode in ("only_", "omit_") for span in SPANS]
SPECS = (("fish", "bird"), ("glass bowl", "wire cage"),
         ("fins, gills", "wings, talons"), ("leave the water", "leave the cage"))
STAGES = {"scan": (128, 74), "window": (5, 38), "transfer": (48, 26),
          "read": (16, 40), "story": (12, 16), "payload": (2, 10)}


def description(point):
    probe, prefix, goal, foil, cap = PROBES[point]
    return dict(point=point, probe=probe, prefix=prefix, target=LABELS[goal],
                foil=LABELS[foil], cap=cap)


def entry(frame, sep, task, point, intro, encode):
    probe, prefix = PROBES[point][:2]
    question = b.question(task, probe)
    user = intro + a.SEPS[sep] + question
    text, prompt, continuation, partition = encode(frame, user, prefix, intro)
    assert len(continuation) == 0 or prefix
    assert len(partition) == len(prompt)
    assert text.endswith("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    return dict(user=user, text=text, prompt_ids=prompt, prefix_ids=continuation,
                input_ids=prompt+continuation, partition=partition)


def short_pair(encode, layout, point, stage, arms):
    frame, sep, task = layout
    inputs = [entry(frame, sep, task, point, b.intro("fresh_short", role), encode)
              for role in ("fish", "clock")]
    fish, clock = [r["input_ids"] for r in inputs]
    assert len(fish) == len(clock)
    noun, = [i for i, t in enumerate(fish) if t != clock[i]]
    assert (fish[noun], clock[noun]) == (7795, 9042)
    assert inputs[0]["partition"] == inputs[1]["partition"]
    partition = inputs[0]["partition"][:]
    assert partition[noun] == "world"
    partition[noun] = "noun"
    if inputs[0]["prefix_ids"]:
        partition += ["prefix"] * (len(inputs[0]["prefix_ids"])-1) + ["last"]
    if point in ("B", "W"):
        assert fish[-1] == 315 and 44783 not in fish
        partition[-1] = "of"
        assert set(partition) == set(SPANS)
    key = "/".join([stage, *layout, point])
    return dict(key=key, stage=stage, frame=frame, sep=sep, task=task, inputs=inputs,
                arms=list(arms), width=len(fish), noun=noun, spans=partition, **description(point))


def story(bits):
    text = a.WORLDS["fish"]
    for bit, (old, new) in zip(bits, SPECS):
        assert text.count(old) == 1
        if bit:
            text = text.replace(old, new)
    return text


def factorial(encode, sep, point):
    cases = list(product((0, 1), repeat=4))
    inputs = [entry("native", sep, "reverse_text", point, story(x), encode) for x in cases]
    ids = [r["input_ids"] for r in inputs]
    width, = set(map(len, ids))
    changes = []
    for mask, n in zip((8, 4, 2, 1), (1, 2, 3, 1)):
        positions = [i for i, v in enumerate(ids[0]) if ids[mask][i] != v]
        assert len(positions) == n
        changes.append(positions)
    for bits, row in zip(cases, ids):
        assert sorted(i for bit, pos in zip(bits, changes) if bit for i in pos) == [
            j for j, v in enumerate(row) if ids[0][j] != v]
    return dict(key=f"story/native/{sep}/reverse_text/{point}", stage="story", frame="native",
                sep=sep, task="reverse_text", inputs=inputs, width=width, changes=changes,
                arms=["".join(map(str, bits)) for bits in cases], **description(point))


def fork(encode, point):
    inputs = [entry("native", sep, "reverse_text", point, story([0]*4), encode) for sep in a.SEPS]
    pos = c1.positions(*(x["input_ids"] for x in inputs))
    return dict(key="payload/native/reverse_text/"+point, stage="payload", frame="native",
                sep="paired", task="reverse_text", inputs=inputs, positions=pos,
                width=len(inputs[0]["input_ids"]), arms=list(c1.ARMS), **description(point))


def schedules(encode):
    scan = []
    for p in ("A", "S", "B", "G"):
        s = short_pair(encode, FOCUS, p, "scan", SCAN)
        for i in range(32):
            scan.append(dict(s, key=s["key"]+"/"+str(i), layer=i, cap=1))
    window = [short_pair(encode, FOCUS, p, "window", WINDOW) for p in "NASBG"]
    transfer = [short_pair(encode, layout, p, "transfer", TEST)
                for layout, p in product(LAYOUTS, "NASBGW")]
    read = [dict(short_pair(encode, layout, p, "read", READ), cap=1)
            for layout, p in product(LAYOUTS, "BW")]
    worlds = [factorial(encode, sep, p) for sep, p in product(
        a.SEPS, ("natural", "direct", "sound", "long", "short", "late"))]
    payload = [fork(encode, "payload_"+k) for k in ("long", "short")]
    result = dict(scan=scan, window=window, transfer=transfer, read=read, story=worlds, payload=payload)
    for stage, batch in result.items():
        size, rows = STAGES[stage]
        assert len(batch) == len({s["key"] for s in batch}) == size
        assert all((1 if stage == "story" else 2)*len(s["arms"]) == rows for s in batch)
    for x, y in zip(*(s["inputs"] for s in payload)):
        assert len(x["input_ids"]) == len(y["input_ids"])
        assert [(a, b) for a, b in zip(x["input_ids"], y["input_ids"]) if a != b] == [(690, 3358)]
    return result


def strength(record, arm):
    n = record["spec"]["arms"].index(arm)*2
    source, edit = record["replies"][:2], record["replies"][n:n+2]
    loss = source[0]["odds"] - edit[0]["odds"]
    gain = edit[1]["odds"] - source[1]["odds"]
    return dict(loss=loss, gain=gain, minimum=min(loss, gain), mean=(loss+gain)/2)


def rank(record, arm, layer, head):
    return dict(layer=layer, head=head, **strength(record, arm))


def select(scan, window):
    order = lambda r: (-r["minimum"], -r["mean"], r["layer"], r["head"])
    heads = sorted([rank(r, "h"+str(h), r["spec"]["layer"], h) for r in scan
                    if r["spec"]["point"] == "B" for h in range(32)], key=order)
    assert len(heads) == 1024
    src, = [r for r in window if r["spec"]["point"] == "B"]
    slots = sorted([rank(src, "only"+str(w), 4*w, -1) for w in range(8)], key=order)
    four = [[x["layer"], x["head"]] for x in heads[:4]]
    control = []
    for l, h in four:
        candidate = (h+16) % 32
        while [l, candidate] in four+control:
            candidate = (candidate+1) % 32
        control.append([l, candidate])
    return dict(H=four[:1], H4=four, control=control[:1], control4=control, D=slots[0]["layer"]//4)
