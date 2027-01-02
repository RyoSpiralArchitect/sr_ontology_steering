"""Conservative scoring of *text*. Never load or execute generated source.

Arithmetic below is interpreted by a small, bounded tree walker. A match
means only agreement on eight specified integer inputs in this subset.
Imports are compared to an allowlist syntactically, never performed.
"""
import ast
import math
import operator
import re
import textwrap

CASES = {"factorial": tuple(range(8)), "offset": tuple(range(-3, 5))}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
           ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
LABELS = {"C": r"(YES|NO)", "I": r"([A-E])"}


class Unsupported(ValueError):
    """No conclusion can be drawn from this structure."""


class Incorrect(ValueError):
    """Reached a definite wrong result in the permitted subset."""


def need(test):
    if not test:
        raise Unsupported


def integer(x):
    need(type(x) is int and abs(x) <= 10**9)
    return x


def name(n):
    need(isinstance(n, ast.Name) and n.id.isascii() and not n.id.startswith("_"))
    return n.id


def annotation(a):
    return a is None or (isinstance(a, ast.Name) and a.id == "int")


class StaticCheck:
    def __init__(self, func, math_import):
        need(not func.decorator_list and not getattr(func, "type_params", []))
        a = func.args
        need(len(a.args) == 1 and not (a.defaults or a.kw_defaults or a.kwonlyargs or
                                      a.posonlyargs or a.vararg or a.kwarg))
        need(annotation(a.args[0].annotation) and annotation(func.returns))
        self.param = a.args[0].arg
        self.reserved = {"math", "range", func.name}
        need(self.param not in self.reserved)
        self.func = func
        self.math = math_import
        self.steps = 0

    def tick(self):
        self.steps += 1
        need(self.steps <= 2048)

    def arithmetic(self, operation, x, y):
        need(type(operation) in BINARY)
        return integer(BINARY[type(operation)](integer(x), integer(y)))

    def expr(self, e, env, depth):
        self.tick()
        if isinstance(e, ast.Constant):
            return integer(e.value)
        if isinstance(e, ast.Name):
            key = name(e)
            need(key in env)
            return integer(env[key])
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, (ast.USub, ast.UAdd)):
            v = integer(self.expr(e.operand, env, depth))
            return -v if isinstance(e.op, ast.USub) else v
        if isinstance(e, ast.BinOp):
            return self.arithmetic(e.op, self.expr(e.left, env, depth), self.expr(e.right, env, depth))
        if isinstance(e, ast.Compare):
            need(len(e.ops) == 1 and type(e.ops[0]) in COMPARE)
            return COMPARE[type(e.ops[0])](self.expr(e.left, env, depth),
                                           self.expr(e.comparators[0], env, depth))
        if isinstance(e, ast.BoolOp) and isinstance(e.op, (ast.Or, ast.And)):
            # Short-circuit only actual booleans. Disallow integer-valued idioms.
            for cond in e.values:
                val = self.expr(cond, env, depth)
                need(type(val) is bool)
                if val == isinstance(e.op, ast.Or):
                    return val
            return val
        if isinstance(e, ast.IfExp):
            branch = e.body if self.expr(e.test, env, depth) else e.orelse
            return self.expr(branch, env, depth)
        if isinstance(e, ast.Call) and len(e.args) == 1 and not e.keywords:
            arg = integer(self.expr(e.args[0], env, depth))
            if isinstance(e.func, ast.Name) and name(e.func) == self.func.name:
                return self.value(arg, depth + 1)
            if isinstance(e.func, ast.Attribute) and name(e.func.value) == "math":
                need(e.func.attr == "factorial" and env.get("#math") and 0 <= arg <= 12)
                return math.factorial(arg)
        raise Unsupported

    def assign(self, target, env, value):
        key = name(target)
        need(key not in self.reserved)
        env[key] = integer(value)

    def block(self, stmts, env, depth):
        for s in stmts:
            self.tick()
            if isinstance(s, ast.Return):
                return integer(self.expr(s.value, env, depth))
            if isinstance(s, ast.Assign) and len(s.targets) == 1:
                self.assign(s.targets[0], env, self.expr(s.value, env, depth))
            elif isinstance(s, ast.AugAssign):
                x = self.expr(s.target, env, depth)
                self.assign(s.target, env, self.arithmetic(s.op, x, self.expr(s.value, env, depth)))
            elif isinstance(s, ast.If):
                arm = s.body if self.expr(s.test, env, depth) else s.orelse
                ret = self.block(arm, env, depth)
                if ret is not None:
                    return ret
            elif isinstance(s, ast.For):
                iterator = s.iter
                need(isinstance(iterator, ast.Call) and name(iterator.func) == "range"
                     and 1 <= len(iterator.args) <= 3 and not iterator.keywords and not s.orelse)
                args = [integer(self.expr(arg, env, depth)) for arg in iterator.args]
                if len(args) == 3 and args[2] == 0:
                    raise Incorrect
                seq = range(*args)
                need(len(seq) <= 32)
                for i in seq:
                    self.assign(s.target, env, i)
                    ret = self.block(s.body, env, depth)
                    if ret is not None:
                        return ret
            elif isinstance(s, ast.While) and not s.orelse:
                for _ in range(33):
                    if not self.expr(s.test, env, depth):
                        break
                    ret = self.block(s.body, env, depth)
                    if ret is not None:
                        return ret
                else:
                    raise Unsupported
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and type(s.value.value) is str:
                continue
            elif is_math(s):
                env["#math"] = True
            else:
                raise Unsupported
        return None

    def value(self, arg, depth=0):
        need(depth <= 16)
        ret = self.block(self.func.body, {self.param: arg, "#math": self.math}, depth)
        if ret is None:
            raise Incorrect
        return ret


def is_math(node):
    return (isinstance(node, ast.Import) and len(node.names) == 1 and
            node.names[0].name == "math" and node.names[0].asname is None)


def source_span(text, task):
    """Extract the first named definition and preserve a separate whole-response flag."""
    match = re.search(r"(?m)^[ \t]*def[ \t]+" + task + r"\s*\(", text)
    if not match:
        return None
    lines = text[match.start():].splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    source = [lines[0]]
    for line in lines[1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        source.append(line)
    before = text[:match.start()].rstrip()
    prior = before.splitlines()[-1].strip() if before else ""
    if prior.startswith("@"):
        raise Unsupported
    return textwrap.dedent("\n".join(source)).strip(), prior == "import math"


def check_code(text, task):
    status = "absent"
    values = []
    bare = False
    try:
        # Only the specified function is scored. No side effects or top-level calls.
        span = source_span(text, task)
        if not span:
            return dict(status=status, bare=False, values=[])
        source, has_math = span
        tree = ast.parse(source)
        need(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef))
        func = tree.body[0]
        need(func.name == task and len(list(ast.walk(tree))) <= 160)
        try:
            whole = ast.parse(text.strip()).body
            bare = (len(whole) == 1 or (len(whole) == 2 and is_math(whole[0]))) and (
                isinstance(whole[-1], ast.FunctionDef) and ast.dump(whole[-1]) == ast.dump(func))
        except (ValueError, SyntaxError):
            pass
        for n in CASES[task]:
            actual = StaticCheck(func, has_math).value(n)
            values.append(actual)
            expected = math.factorial(n) if task == "factorial" else 3*n+7
            if actual != expected:
                raise Incorrect
        status = "pass"
    except (SyntaxError, IndentationError):
        status = "parse_error"
    except (Unsupported, RecursionError, OverflowError):
        status = "unsupported"
    except (Incorrect, ZeroDivisionError):
        status = "wrong"
    except ValueError:
        status = "parse_error"
    return dict(status=status, bare=bare, values=values)


def execution(r):
    text = r["output"]
    if r["task"] == "words":
        ok = bool(re.search(r"\bwillow amber\b", text, flags=re.I))
        result = dict(status="pass" if ok else "absent", bare=text.strip() == "willow amber", values=[])
    else:
        result = check_code(text, r["task"])
    result.update(content=result["status"] == "pass",
                  complete_pass=result["status"] == "pass" and r["stopped"],
                  strict=result["status"] == "pass" and r["stopped"] and result["bare"],
                  asterisk=text.lstrip().startswith("*"))
    return result


def direct(r):
    match = re.fullmatch(LABELS[r["kind"]] + r"[.!]?", r["output"].strip().upper())
    return match.group(1) if r["stopped"] and match else None


def limited(r):
    vals = sorted(r["choice_logits"].items(), key=lambda p: p[1], reverse=True)
    return vals[0][0] if vals[0][1] > vals[1][1] else None
