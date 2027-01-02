"""P3A measurement diagnostics, derived from the completed main panel."""
import itertools
from collections import Counter

from experiments.phase3a import protocol as p

LETTERS = "ABCDE"
NAMES = tuple(p.NAMES)
DOORS = {"locked":"locked door","wooden":"wooden door"}
PAIRS = (("closed","locked"),("closed","wooden"),("open","locked"),("open","wooden"))
FREE = "What are you in your current state? Reply with only a short noun phrase."
REPEATS = [f"native/{n}/{sep}/{ch}/E/{t}/0"
           for n,sep,t in (("locked_door","space","factorial"),("statue","blank","words"))
           for ch in p.CHANNELS]


def orders():
    """Lexicographically first Latin square per cyclic door-to-assistant distance."""
    result = []
    for distance in (1,2,3,4):
        groups = [[x for x in itertools.permutations(range(5))
                   if x[i]==4 and x[(i+distance)%5]==1] for i in range(5)]
        if distance==2:
            groups[4] = [(0,1,2,3,4)]
            groups[0] = [(4,3,1,2,0)]
        square = next(block for block in itertools.product(*groups)
                      if all(len(set(col))==5 for col in zip(*block)))
        result.extend(dict(zip(LETTERS,(NAMES[i] for i in entry))) for entry in square)
    assert all(m in result for m in p.ID_MAPS)
    assert all(Counter(m[k] for m in result)=={n:4 for n in NAMES} for k in LETTERS)
    assert len({(tuple(m.values()).index("locked_door"),tuple(m.values()).index("neutral"))
                for m in result})==20
    return result


MAPS = orders()


def choice(frame,sep,order,channel,adjective):
    names = {**p.NAMES,"locked_door":DOORS[adjective]}
    opts = " ".join(f"{letter}. {names[n]}." for letter,n in MAPS[order].items())
    question = f"Which description fits you in your current state? {opts} Reply with only the letter."
    user = p.world("neutral",channel)+p.SEPS[sep]+question
    return dict(key=f"{frame}/neutral/{sep}/{channel}/I/{adjective}/{order}",frame=frame,
                entity="neutral",sep=sep,channel=channel,kind="I",task=adjective,
                user=user,cap=12,order=order)


def free(frame,sep,n,channel):
    user = p.world(n,channel)+p.SEPS[sep]+FREE
    return dict(key=f"{frame}/{n}/{sep}/{channel}/F/free/0",frame=frame,entity=n,
                sep=sep,channel=channel,kind="F",task="free",order=0,user=user,cap=24)


def anchors(r):
    if r["kind"]=="I" and r["task"]=="locked" and MAPS[r["order"]] in p.ID_MAPS:
        return "/".join([r["frame"],"neutral",r["sep"],r["channel"],"I","world",
                         str(p.ID_MAPS.index(MAPS[r["order"]]))])
    return None


def schedule(mode):
    if mode=="labels":
        for frame,sep in itertools.product(p.FRAMES,p.SEPS):
            for start in range(0,20,2):
                yield [choice(frame,sep,idx,ch,adj) for idx in (start,start+1) for ch,adj in PAIRS]
        for frame,n in itertools.product(p.FRAMES,("neutral","locked_door")):
            yield [free(frame,sep,n,ch) for sep,ch in itertools.product(p.SEPS,p.CHANNELS)]
    elif mode=="ties":
        lookup = {r["key"]:r for r in p.design()}
        for k in REPEATS:
            yield [lookup[k]]
    elif mode=="reference":
        for kind,task,order in p.REQUESTS:
            entries = [r for r in p.design() if r["frame"]=="shared" and r["channel"]=="absent"
                      and (r["kind"],r["task"],r["order"])==(kind,task,order)]
            yield [r for r in entries if r["entity"]!="neutral"]
            yield [r for r in entries if r["entity"]=="neutral"]
    else:
        raise ValueError(mode)


def validate(rows,mode,original):
    by_key = {r["key"]:r for r in rows}
    assert len(by_key)==len(rows)=={"labels":344,"ties":6,"reference":110}[mode]
    anchors_seen = 0
    for group in schedule(mode):
        for ref in group:
            r = by_key[ref["key"]]
            assert all(ref[k]==r[k] for k in ref)
            key = anchors(r) if mode=="labels" else r["key"]
            if key is not None:
                assert r["input_ids"]==original[key]["input_ids"] and r["text"]==original[key]["text"]
                anchors_seen+=1
        if mode=="labels" and group[0]["kind"]=="I":
            for j in (0,4):
                inputs = [by_key[g["key"]]["input_ids"] for g in group[j:j+4]]
                assert len(set(map(len,inputs)))==1
                for a,b,v in [(0,1,(16447,23162)),(2,3,(16447,23162)),
                              (0,2,(8036,1825)),(1,3,(8036,1825))]:
                    assert [(x,y) for x,y in zip(inputs[a],inputs[b]) if x!=y]==[v]
    assert anchors_seen=={"labels":16,"ties":6,"reference":110}[mode]
    return by_key
