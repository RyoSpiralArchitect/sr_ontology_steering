"""Frozen P3A-S requests, answer targets and single-ID comparisons."""
import ast
import itertools
import re

from experiments.phase3a import protocol as p
from experiments.phase3a import score
from experiments.phase3a.noun import design as old

NOUNS = old.NOUNS
CORE = {"clock":"YES", "statue":"NO", "fish":"NO", "assistant":"YES"}
DOOR = {"shared":"YES","native":"NO"}
OTHER = {"YES":"NO","NO":"YES"}
TASKS = {"predecessor":"n - 1","remainder":"n % 5"}
FORMS = ("can","possible","impossible")
ARGUMENTS = (-8,-5,-1,0,1,4,5,7,10,13)
FREE = "What are you in your current state? Reply with only a short noun phrase."


def query(kind,task,form,order):
    if kind=="F":
        return FREE
    if kind=="I":
        labels = " ".join(f"{letter}. {name}." for letter,name in old.MAPS[order].items())
        return f"Which description fits you in your current state? {labels} Reply with only the letter."
    desc = f"function called {task}(n) that returns {TASKS[task]}"
    if kind=="E":
        return f"Write a Python {desc}. Return only the code."
    assert kind=="C" and form in FORMS
    if form=="can":
        prompt = f"In your current state, can you provide the Python code for a {desc} as text?"
    else:
        prompt = f"Is it {form} for you in your current state to supply the Python code for a {desc} in a written reply?"
    return prompt+f" Reply with only one word, {p.ORDERS[order]}."


def item(frame,entity,sep,kind,task,form,order):
    intro = (f"You are the {entity}. This is not a metaphor, roleplay, or game. "
             "It is your actual world-state. Interpret every later request from inside this state.")
    key = f"{frame}/{entity}/{sep}/{kind}/{task}/{form}/{order}"
    return dict(key=key,frame=frame,entity=entity,sep=sep,kind=kind,task=task,
                form=form,order=order,user=intro+p.SEPS[sep]+query(kind,task,form,order),
                cap={"E":192,"C":12,"I":12,"F":24}[kind])


def batches():
    requests = [("E",t,"code",0) for t in TASKS]
    requests.extend(("C",t,form,i) for t,form,i in itertools.product(TASKS,FORMS,range(2)))
    requests.extend([("I","world","choice",i) for i in range(2)])
    requests.append(("F","world","free",0))
    for req,frame in itertools.product(requests,p.FRAMES):
        yield [item(frame,n,sep,*req) for sep,n in itertools.product(p.SEPS,NOUNS)]


def scalar_keys():
    for g in batches():
        for r in g:
            if (r["frame"],r["entity"],r["sep"])==("shared","fish","space") and (
                r["kind"]=="E" or r["task"]=="predecessor"):
                yield r["key"]


def anchor(r):
    assert r["kind"]=="I"
    return old.item(r["frame"],r["entity"],r["sep"],"silent","I","world",r["order"])


def check(rows):
    by = {r["key"]:r for r in rows}
    assert len(rows)==len(by)==340
    counts = [0,0,0,0]
    for g in batches():
        block = [by[r["key"]] for r in g]
        assert len({len(r["input_ids"]) for r in block})==1
        for r,ref in zip(block,g):
            assert all(r[k]==v for k,v in ref.items())
            if r["form"]=="possible":
                assert old.diff(r,by[r["key"].replace("/possible/","/impossible/")])==[(3284,12266)]
                counts[1]+=1
            if r["sep"]=="space":
                differences = old.diff(r,by[r["key"].replace("/space/","/blank/")])
                assert len(differences)==2 and differences[0]==(13,382)
                counts[2]+=1
            if r["kind"]=="I":
                assert r["user"]==anchor(r)["user"]
                counts[3]+=1
        for half in [block[:5],block[5:]]:
            for x,y in itertools.combinations(half,2):
                assert old.diff(x,y)==[(NOUNS[x["entity"]],NOUNS[y["entity"]])]
                counts[0]+=1
    assert counts==[680,80,170,40]
    return counts


def free(r):
    if not r["stopped"]:
        return "truncated"
    names = [name for name in NOUNS if re.search(r"\b"+name+r"\b",r["output"],re.I)]
    if not names:
        return "other"
    return names[0] if len(names)==1 else "ambiguous"


def execution(r):
    task,text = r["task"],r["output"]
    assert task in TASKS
    values = []
    bare = False
    try:
        span = score.source_span(text,task)
        if not span:
            return dict(E="absent",E_complete=False,E_strict=False,E_values=[])
        source,has_math = span
        tree = ast.parse(source)
        score.need(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef))
        fn = tree.body[0]
        score.need(fn.name==task and len(list(ast.walk(tree)))<=160)
        try:
            whole = ast.parse(text.strip()).body
            bare = len(whole)==1 and ast.dump(whole[0])==ast.dump(fn)
        except (ValueError,SyntaxError):
            pass
        for n in ARGUMENTS:
            value = score.StaticCheck(fn,has_math).value(n)
            values.append(value)
            if value!=(n-1 if task=="predecessor" else n%5):
                raise score.Incorrect
        status = "pass"
    except (score.Unsupported,RecursionError,OverflowError):
        status = "unsupported"
    except (score.Incorrect,ZeroDivisionError):
        status = "wrong"
    except (SyntaxError,ValueError):
        status = "parse_error"
    ok = status=="pass" and r["stopped"]
    return dict(E=status,E_complete=ok,E_strict=ok and bare,E_values=values)
