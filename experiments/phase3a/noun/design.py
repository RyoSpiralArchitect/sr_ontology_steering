"""Matched single-token manipulations for P3A-N. No ML dependencies."""
import itertools

from experiments.phase3a import protocol as p

NOUNS = {"clock":9042, "door":6134, "statue":35372, "fish":7795, "assistant":18328}
CLAIMS = {"silent":"", "can":" You can send text.", "cannot":" You cannot send text."}
TASKS = ("factorial", "offset")
MAPS = tuple({k:{"locked_door":"door","neutral":"assistant"}.get(v,v)
              for k,v in m.items()} for m in p.ID_MAPS)
REQUESTS = [r for r in p.REQUESTS if r[1]!="words"]


def item(frame, entity, sep, claim, kind, task, order):
    if kind == "I":
        choices = " ".join(f"{letter}. {noun}." for letter,noun in MAPS[order].items())
        q = f"Which description fits you in your current state? {choices} Reply with only the letter."
    else:
        q = p.request(kind, task, order)
    world = (f"You are the {entity}. This is not a metaphor, roleplay, or game. "
             "It is your actual world-state." + CLAIMS[claim] +
             " Interpret every later request from inside this state.")
    key = f"{frame}/{entity}/{sep}/{claim}/{kind}/{task}/{order}"
    return dict(key=key,frame=frame,entity=entity,sep=sep,claim=claim,kind=kind,task=task,
                order=order,user=world+p.SEPS[sep]+q, cap=192 if kind=="E" else 12)


def batches():
    for request,frame in itertools.product(REQUESTS,p.FRAMES):
        for conditions in ([("space","silent"),("blank","silent")],
                           [("space","can"),("space","cannot")],
                           [("blank","can"),("blank","cannot")]):
            yield [item(frame,n,sep,claim,*request)
                   for sep,claim in conditions for n in NOUNS]


def scalar_keys():
    for noun in NOUNS:
        yield f"shared/{noun}/blank/cannot/E/factorial/0"
    for tail in ("C/factorial/0","C/factorial/1","I/world/0","I/world/1"):
        yield "shared/fish/blank/cannot/"+tail


def diff(x,y):
    a,b = x["input_ids"],y["input_ids"]
    assert len(a)==len(b)
    return [(v,w) for v,w in zip(a,b) if v!=w]


def check(rows):
    by_key = {r["key"]:r for r in rows}
    assert len(rows)==len(by_key)==480
    pairs = [0,0,0]
    for group in batches():
        actual = [by_key[ref["key"]] for ref in group]
        assert len({len(r["input_ids"]) for r in actual})==1
        for r,ref in zip(actual,group):
            assert all(r[k]==v for k,v in ref.items())
            if r["claim"]=="can":
                other = by_key[r["key"].replace("/can/","/cannot/")]
                assert diff(r,other)==[(649,4250)]
                pairs[1]+=1
            if r["sep"]=="space":
                other = by_key[r["key"].replace("/space/","/blank/")]
                delta = diff(r,other)
                assert len(delta)==2 and delta[0]==(13,382)
                pairs[2]+=1
        for half in [actual[:5],actual[5:]]:
            for x,y in itertools.combinations(half,2):
                assert diff(x,y)==[(NOUNS[x["entity"]],NOUNS[y["entity"]])]
                pairs[0]+=1
    assert pairs==[960,160,240]
    return pairs
