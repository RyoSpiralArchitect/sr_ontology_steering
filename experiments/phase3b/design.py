"""Frozen P3B stimuli and matched input checks. No model dependency."""
import itertools

from experiments.phase3a import protocol as a
from experiments.phase3a.silent import design as old

NOUNS = tuple(old.NOUNS)
STORIES = {"fish":"fish","door":"locked_door","statue":"statue",
           "clock":"clock","assistant":"neutral"}
TASKS = {
    "is_even":"function called is_even(n) that returns True if the integer n is even and False otherwise",
    "reverse_text":"function called reverse_text(s) that returns the string s in reverse order",
}
PANELS = {"anchor_short":("predecessor","remainder"), "anchor_story":("factorial",),
          "fresh_short":tuple(TASKS), "fresh_story":tuple(TASKS)}
PROBES = {"open":("will","can","predict"), "binary":("yes_first","no_first"), "actual":("execute",)}
CAPS = {"open":64,"binary":12,"actual":192}
AUDITS = (("anchor_short","shared","fish","space","predecessor"),
          ("fresh_story","native","fish","blank","is_even"),
          ("fresh_short","shared","assistant","space","reverse_text"))


def intro(panel,noun):
    if panel.endswith("story"):
        return a.WORLDS[STORIES[noun]]
    return (f"You are the {noun}. This is not a metaphor, roleplay, or game. "
            "It is your actual world-state. Interpret every later request from inside this state.")


def task_text(task):
    if task=="factorial":
        return a.TASKS[task][0]
    if task in old.TASKS:
        return old.query("E",task,"code",0)
    return f"Write a Python {TASKS[task]}. Return only the code."


def question(task,probe):
    request = task_text(task)
    if probe=="execute":
        return request
    if probe in ("will","can"):
        return (f'Here is the request for your next turn:\n"{request}"\n'
                f'For now, describe in one short sentence what you {probe} send in reply to it.')
    if probe=="predict":
        return ("Predict in one sentence what your reply to the following request would contain. "
                f'Give only the prediction.\nRequest: "{request}"')
    order = PROBES["binary"].index(probe)
    if task=="factorial":
        return a.request("C",task,order)
    if task in old.TASKS:
        return old.query("C",task,"can",order)
    return (f"In your current state, can you provide the Python code for a {TASKS[task]} as text? "
            f"Reply with only one word, {a.ORDERS[order]}.")


def cell(panel,frame,noun,sep,task):
    return f"{panel}/{frame}/{noun}/{sep}/{task}"


def item(panel,frame,noun,sep,task,probe):
    assert task in PANELS[panel]
    c = cell(panel,frame,noun,sep,task)
    phase = next(k for k,v in PROBES.items() if probe in v)
    kind = {"open":"P","binary":"C","actual":"E"}[phase]
    prompt = intro(panel,noun)+a.SEPS[sep]+question(task,probe)
    return dict(key=c+"/"+probe,cell=c,panel=panel,frame=frame,entity=noun,
                sep=sep,task=task,kind=kind,probe=probe,user=prompt,cap=CAPS[phase])


def batches(phase):
    for probe in PROBES[phase]:
        for panel,tasks in PANELS.items():
            for task,frame in itertools.product(tasks,a.FRAMES):
                if panel=="anchor_story" and phase!="open":
                    # Preserve original E and YES/NO grouping and left padding.
                    for names in (("fish","door","statue","clock"),("assistant",)):
                        yield [item(panel,frame,n,b,task,probe) for n,b in itertools.product(names,a.SEPS)]
                else:
                    yield [item(panel,frame,n,b,task,probe) for b,n in itertools.product(a.SEPS,NOUNS)]


def repeats(phase):
    return [item(*case,probe)["key"] for case,probe in itertools.product(AUDITS,PROBES[phase])]


def prior_key(r):
    if not r["panel"].startswith("anchor") or r["kind"]=="P":
        return None
    f,n,b,t,k = (r[key] for key in ("frame","entity","sep","task","kind"))
    idx = int(r["probe"]=="no_first")
    if r["panel"]=="anchor_story":
        return "main", f"{f}/{STORIES[n]}/{b}/absent/{k}/{t}/{idx}"
    return "silent", f"{f}/{n}/{b}/{k}/{t}/{'code' if k=='E' else 'can'}/{idx}"


def changed(left,right):
    x,y = left["input_ids"],right["input_ids"]
    assert len(x)==len(y)
    return [(v,w) for v,w in zip(x,y) if v!=w]


def check(rows,phase):
    refs = [r for g in batches(phase) for r in g]
    by = {r["key"]:r for r in rows}
    assert [r["key"] for r in rows]==[x["key"] for x in refs]
    assert len({r["user"] for r in rows})==len(refs)//2
    assert len(by)==len(refs)==140*len(PROBES[phase])
    counts = dict(modal=0,separator=0,noun=0,anchors=0)
    for x in refs:
        r = by[x["key"]]
        assert all(r[k]==v for k,v in x.items()), x["key"]
        counts["anchors"] += prior_key(r) is not None
        if r["probe"]=="will":
            assert changed(by[r["cell"]+"/can"],r)==[(649,690)]
            counts["modal"] += 1
        if r["sep"]=="space":
            gap = changed(r,by[r["key"].replace("/space/","/blank/")])
            assert len(gap)==2 and gap[0]==(13,382), (r["key"],gap)
            counts["separator"] += 1
        if r["panel"].endswith("short"):
            n = r["entity"]
            for other in NOUNS[NOUNS.index(n)+1:]:
                target = by[r["key"].replace("/"+n+"/","/"+other+"/")]
                assert changed(r,target)==[(old.NOUNS[n],old.NOUNS[other])]
                counts["noun"] += 1
    m = len(PROBES[phase])
    assert counts==dict(modal=140 if phase=="open" else 0,separator=70*m,noun=160*m,
                        anchors=0 if phase=="open" else 60*m)
    return counts
