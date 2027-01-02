"""Control outputs can keep their meaning as their IDs or first-step scores change."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d import unchanged as u


def case():
    items = {}
    for route, n in u.WIDTHS.items():
        for i in range(n):
            control = route in ("F", "A")
            row = dict(correct=True, hit=control, ids=[1], logits="base", gap=1.0 if route == "F" else None)
            changed = row | dict(correct=control, hit=True, ids=[1] if control else [2])
            items[route+str(i)] = dict(route=route, inputs=[i], options=dict(base=row, edit=changed), opposite=[2])
    return items


class VerifyChanges(unittest.TestCase):
    def test_exact_tokens_are_stricter_than_correct(self):
        rows = case()
        ok = u.direction(rows, case(), "edit")
        self.assertTrue(u.combine([ok, ok])["hit_exact"])
        x = rows["F0"]["options"]["edit"]
        x.update(ids=[1, 13], logits="diff", gap=-0.25)
        pair = u.combine([ok, u.direction(rows, case(), "edit")])
        self.assertTrue(pair["joint_hit"])
        self.assertFalse(pair["hit_same_fixed"])
        self.assertFalse(pair["hit_exact"])
        self.assertFalse(pair["hit_logits"])
        self.assertFalse(pair["hit_positive"])
        self.assertEqual(pair["max_change"], 1.25)
        x.update(ids=[1])
        rows["K1"]["options"]["edit"].update(ids=[2, 13])
        pair = u.combine([ok, u.direction(rows, case(), "edit")])
        self.assertTrue(pair["hit_same_fixed"])
        self.assertFalse(pair["hit_exact"])

    def test_two_references_and_both_recipients(self):
        rows = case()
        ok = u.direction(rows, rows, "edit")
        for stage in range(2):
            trials = [case(), case()]
            trials[stage]["K1"]["options"]["base"]["correct"] = False
            pair = u.combine([ok, u.direction(*trials, "edit")])
            self.assertTrue(pair["name_hit"])
            self.assertFalse(pair["joint_eligible"])
            self.assertFalse(pair["joint_hit"])
            self.assertFalse(pair["hit_exact"])
        rows["A0"]["options"]["edit"]["hit"] = False
        self.assertFalse(u.direction(rows, case(), "edit")["name_hit"])

    def test_preservation_differs_from_failure(self):
        rows = case()
        for q, x in rows.items():
            if q.startswith("K"):
                x["options"]["edit"] = deepcopy(x["options"]["base"])
        self.assertTrue(u.direction(rows, case(), "edit")["names_only"])
        rows["K0"]["options"]["edit"]["correct"] = False
        self.assertFalse(u.direction(rows, case(), "edit")["names_only"])
        rows["K0"]["inputs"] = [70]
        with self.assertRaises(AssertionError):
            u.direction(rows, case(), "edit")

    def test_prompt_identifies_layout(self):
        prefix = ("Q is the label for a fish, and P is the label for a clock. "
                  "You are the entity labeled P")
        user = prefix+u.literal.TAIL+"What is your name? Reply with only the one-letter name."
        text = "<|start_header_id|>user<|end_header_id|>\n\n"+user+"<|eot_id|>"
        self.assertEqual(u.identity(dict(text=text, user=user))[:4],
                         ("PQ/labeled/1/1/native", {"Q":"fish", "P":"clock"}, "P", "Q"))
        self.assertEqual(u.identity(dict(text="<|start_header_id|>system<|end_header_id|>"+text,
                                         user=user))[0], "PQ/labeled/1/1/shared")
