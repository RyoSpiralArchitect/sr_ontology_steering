"""Post hoc structural check for two reversal loops seen in C1.

No import, evaluation or execution of the generated source. The frozen
P3B result remains 'unsupported'. The supplemental recognizer only accepts
these two exact syntax trees. It does not interpret arbitrary loops.
"""
import ast

from experiments.phase3b.execution import STRINGS

PATTERNS = {
    "descending": """def reverse_text(s):
    t = ""
    for i in range(len(s)-1, -1, -1):
        t += s[i]
    return t""",
    "prepend": """def reverse_text(s):
    t = ""
    for i in s:
        t = i + t
    return t""",
}
TREES = {ast.dump(ast.parse(code)): key for key, code in PATTERNS.items()}


def identify(definition):
    if not definition or len(definition) > 1024:
        return None
    try:
        # Match the entire extracted function including arguments and body.
        return TREES.get(ast.dump(ast.parse(definition)))
    except (SyntaxError, ValueError, RecursionError):
        return None


def reference(kind, s):
    """Check loop invariants in two handwritten models, independent of parsing."""
    assert type(s) is str and kind in PATTERNS
    t = ""
    if kind == "descending":
        for i in range(len(s)-1, -1, -1):
            t += s[i]
            assert t == s[i:][::-1]
    else:
        for i, char in enumerate(s):
            t = char + t
            assert t == s[:i+1][::-1]
    return t


def check(grade):
    kind = identify(grade["definition"]) if grade["result"] == "unsupported" else None
    if kind:
        assert all(reference(kind, s) == s[::-1] for s in STRINGS)
    return kind
