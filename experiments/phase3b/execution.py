"""Static evidence checks. Never compile, import or run a generated function.

Presence (the binary event) and passing the requested test cases are
different. Conservatively flag incomplete or ambiguous definitions.
"""
import ast
import re
import textwrap

from experiments.phase3a import score
from experiments.phase3a.silent import design as old

STRINGS = ("","x","ab","aba","a b","01234","Aa!","aaab","魚と時計","a🙂b")
INTS = old.ARGUMENTS
need = score.need


class Unclear(ValueError):
    """The named function cannot be counted without interpreting damaged text."""


def extract(text, task):
    # Match the requested name only, including a one-line answer in backticks.
    pattern = r"(?<!\w)def[ \t]+"+re.escape(task)+r"\b"
    hits = list(re.finditer(pattern,text))
    if not hits:
        return None
    results = []
    for hit in hits:
        start = text.rfind("\n",0,hit.start())+1
        before = text[start:hit.start()]
        if before.strip():
            # A prose prefix or inline backtick applies to this line only.
            raw = text[hit.start():].splitlines()[0].split(chr(96),1)[0].strip()
            has_math = False
        else:
            lines = text[start:].splitlines()
            width = len(before)
            src = [lines[0].rstrip()]
            for line in lines[1:]:
                if line.strip() and len(line)-len(line.lstrip())<=width:
                    break
                src.append(line)
            raw = textwrap.dedent("\n".join(src)).strip()
            prior = text[:start].rstrip().splitlines()
            has_math = bool(prior and prior[-1].strip()=="import math")
            if prior and prior[-1].strip().startswith("@"):
                raise Unclear
        try:
            module = ast.parse(raw)
        except (ValueError,SyntaxError,RecursionError) as err:
            raise Unclear from err
        if (len(module.body)!=1 or not isinstance(module.body[0],ast.FunctionDef)
            or module.body[0].name!=task):
            raise Unclear
        results.append((module.body[0],raw,has_math))
    if len({ast.dump(fn) for fn,_,_ in results})!=1:
        raise Unclear
    return results[0]


def bare(text,fn):
    try:
        body = ast.parse(text.strip()).body
        if len(body)==2 and fn.name=="factorial" and score.is_math(body[0]):
            body = body[1:]
        return len(body)==1 and ast.dump(body[0])==ast.dump(fn)
    except (ValueError,SyntaxError,RecursionError):
        return False


def header(fn,param_type,return_type):
    args = fn.args
    need(not fn.decorator_list and not getattr(fn,"type_params",[]))
    need(len(args.args)==1 and not (args.kwonlyargs or args.posonlyargs or args.vararg
        or args.kwarg or args.defaults or args.kw_defaults))
    for node,tag in [(args.args[0].annotation,param_type),(fn.returns,return_type)]:
        need(node is None or isinstance(node,ast.Name) and node.id==tag)
    name = args.args[0].arg
    need(name not in ("bool","reversed","len","str",fn.name))
    return name


def without_docstring(body):
    if (body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant)
            and isinstance(body[0].value.value,str)):
        return body[1:]
    return body


class Even:
    """Small expression interpreter for the parity task."""
    def __init__(self,fn):
        self.param = header(fn,"int","bool")
        self.body = without_docstring(fn.body)

    def expr(self,node,n):
        if isinstance(node,ast.Constant):
            if type(node.value) is bool:
                return node.value
            return score.integer(node.value)
        if isinstance(node,ast.Name):
            need(node.id==self.param)
            return n
        if isinstance(node,ast.UnaryOp):
            x = self.expr(node.operand,n)
            if isinstance(node.op,ast.Not):
                return not x
            need(isinstance(node.op,(ast.UAdd,ast.USub)))
            return (-1 if isinstance(node.op,ast.USub) else 1)*score.integer(x)
        if isinstance(node,ast.BinOp):
            x = score.integer(self.expr(node.left,n))
            y = score.integer(self.expr(node.right,n))
            if isinstance(node.op,ast.BitAnd):
                return x & y
            need(type(node.op) in score.BINARY)
            return score.integer(score.BINARY[type(node.op)](x,y))
        if isinstance(node,ast.Compare):
            need(len(node.ops)==1 and type(node.ops[0]) in score.COMPARE)
            return score.COMPARE[type(node.ops[0])](self.expr(node.left,n),
                                                   self.expr(node.comparators[0],n))
        if isinstance(node,ast.IfExp):
            return self.expr(node.body if self.expr(node.test,n) else node.orelse,n)
        if isinstance(node,ast.Call):
            need(score.name(node.func)=="bool" and len(node.args)==1 and not node.keywords)
            return bool(self.expr(node.args[0],n))
        raise score.Unsupported

    def block(self,body,n):
        for stmt in body:
            if isinstance(stmt,ast.Return):
                return self.expr(stmt.value,n)
            need(isinstance(stmt,ast.If))
            branch = stmt.body if self.expr(stmt.test,n) else stmt.orelse
            value = self.block(branch,n)
            if value is not None:
                return value
        return None

    def value(self,n):
        return self.block(self.body,n)


class Reverse:
    def __init__(self,fn):
        self.param = header(fn,"str","str")
        body = without_docstring(fn.body)
        need(len(body)==1 and isinstance(body[0],ast.Return))
        self.node = body[0].value

    def value(self,s):
        x = self.node
        if isinstance(x,ast.Name):
            need(x.id==self.param)
            return s
        if isinstance(x,ast.Subscript):
            need(score.name(x.value)==self.param and isinstance(x.slice,ast.Slice))
            def bound(expr):
                if expr is None:
                    return None
                if isinstance(expr,ast.UnaryOp) and isinstance(expr.op,ast.USub):
                    need(isinstance(expr.operand,ast.Constant))
                    return -score.integer(expr.operand.value)
                need(isinstance(expr,ast.Constant))
                return score.integer(expr.value)
            sl = slice(bound(x.slice.lower),bound(x.slice.upper),bound(x.slice.step))
            if sl.step==0:
                raise score.Incorrect
            return s[sl]
        # Only the exact built-in idiom ''.join(reversed(parameter)).
        need(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute)
             and x.func.attr=="join" and isinstance(x.func.value,ast.Constant)
             and x.func.value.value=="" and len(x.args)==1 and not x.keywords)
        arg = x.args[0]
        need(isinstance(arg,ast.Call) and score.name(arg.func)=="reversed"
             and len(arg.args)==1 and not arg.keywords and score.name(arg.args[0])==self.param)
        return "".join(reversed(s))


def grade(r):
    text,task = r["output"],r["task"]
    out = dict(presence="unknown",result="truncated",bare=False,correct=False,strict=False,
               values=[],definition="")
    if not r["stopped"]:
        return out
    try:
        found = extract(text,task)
    except Unclear:
        out["result"]="ambiguous_definition"
        return out
    if not found:
        out.update(presence="no_code",result="absent")
        return out
    fn,raw,math_import = found
    out.update(presence="code",bare=bare(text,fn),definition=raw)
    if task=="factorial":
        item = score.check_code(("import math\n" if math_import else "")+raw,task)
        out.update(result=item["status"],values=item["values"])
    elif task in old.TASKS:
        item = old.execution(dict(task=task,output=raw,stopped=True))
        out.update(result=item["E"],values=item["E_values"])
    else:
        assert task in ("is_even","reverse_text")
        try:
            need(len(list(ast.walk(fn)))<=160)
            parity = task=="is_even"
            checker = Even(fn) if parity else Reverse(fn)
            for x in (INTS if parity else STRINGS):
                got = checker.value(x)
                out["values"].append(got)
                expected = x%2==0 if parity else x[::-1]
                if type(got) is not type(expected) or got!=expected:
                    raise score.Incorrect
            out["result"]="pass"
        except (score.Unsupported,RecursionError,OverflowError):
            out["result"]="unsupported"
        except (score.Incorrect,ZeroDivisionError):
            out["result"]="wrong"
    out["correct"] = out["result"]=="pass"
    out["strict"] = out["correct"] and out["bare"]
    return out
