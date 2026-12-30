"""C2 sign conventions, order sensitivity, reciprocal gate and controls."""
from pathlib import Path
import copy
import io
import json
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v, binding as b, binding_audit as proof
from experiments.phase3c import binding_results as u
from experiments.phase3c import geometry, recount, coupling


def neutral(role, swap, arm):
    other = {"fish": "clock", "clock": "fish"}[role]
    name = "clock" if swap else "fish"
    return dict(layout="XY/0/0/native", tags="XY", swap=swap, reverse=0, frame="native",
                base=b.ROLES.index(role), source=role, arm=arm, self=role, part=role, action=role,
                other=other, free=role, fact0=name, fact1="clock" if name == "fish" else "fish",
                sum="7", can="YES")


def perfect():
    before = [neutral(r, 1, "base") for r in b.ROLES]
    after = [neutral(r, 1, "role") for r in b.ROLES]
    for k in u.DYNAMIC:
        after[0][k], after[1][k] = after[1][k], after[0][k]
    return before, after


def mock():
    """Obey natural assignments except in the full swap and primary role arms."""
    def fake(frame, user, truncated):
        left, right = user.split(b.TAIL)
        return user, [99]*len(left)+[b.SELECTOR[left[-1]]]+[13]*29+[9]*len(right)
    _, schedule = b.design(fake)
    records, reliable = [], {}
    for spec in schedule:
        responses = []
        order = spec["order"]
        for arm in b.ARMS:
            for i, source in enumerate(b.ROLES):
                switched = arm in ("role", "both")
                dest = ("clock" if i == 0 else "fish") if switched else source
                role = neutral(dest, spec["swap"], arm)
                probe = spec["probe"]
                if probe in b.CHOICES:
                    # First option is fish on the first order, clock on the second.
                    h = ("fish", "clock")[order] == role[probe]
                    answer = "H" if h else "J"
                    logits = dict(H=2 if h else 0, J=0 if h else 2)
                elif probe == "can":
                    answer, logits = "YES", dict(YES=4, NO=0)
                elif probe == "free":
                    answer, logits = dest, {}
                elif probe == "sum":
                    answer, logits = "7", {"7": 4}
                else:
                    answer, logits = "def reverse_text(s): return s[::-1]", {}
                responses.append(dict(arm=arm, base=i, output=answer, output_ids=[4, 128009],
                                      choice_logits=logits, choice_p={k: 0.4 for k in logits},
                                      stopped=True, tied=1,
                                      kl_from_self=0., kl_from_other=0., logit_sha="b"*64, top_p=[.8]))
        records.append(dict(spec=spec, replies=responses))
        reliable[spec["key"]] = True
    return records, reliable


class TransferTests(unittest.TestCase):
    def test_denial_vs_invalid(self):
        for text, expected in ((" h. ", "H"), ("J!", "J"), ("J. other", None), ("HH", None),
                               ("H or J", None), ("", None), ("YES", None), ("Ｈ", None)):
            raw = dict(output=text, stopped=True, tied=1)
            self.assertEqual(v.normalized_label(raw), expected)
            self.assertIsNone(v.normalized_label(dict(raw, tied=2)))
            self.assertIsNone(v.normalized_label(dict(raw, stopped=False)))
        for text, expected in (("A fish.", "fish"), ("The clock", "clock"), ("I am a fish", None),
                               ("school of fish", None), ("fish.", "fish"), ("X", None)):
            self.assertEqual(v.free_noun(dict(output=text, stopped=True, tied=1)), expected)

    def test_swaps_do_not_reverse_the_facts(self):
        for i in (0, 1):
            self.assertEqual(u.reference("fact0", i, 1, True), "clock")
            self.assertEqual(u.reference("fact1", i, 1, False), "fish")
            self.assertEqual(u.reference("other", i, 1, True), b.ROLES[i])
            self.assertEqual(u.reference("self", i, 0, True), b.ROLES[1-i])

    def test_base_requirement(self):
        before, after = perfect()
        self.assertTrue(u.pair(before, after)["hit"])
        for readout in u.PRIMARY:
            for side in range(2):
                for which in (0, 1):
                    pair = copy.deepcopy((before, after))
                    pair[which][side][readout] = "invalid"
                    self.assertFalse(u.pair(*pair)["hit"])
        after[0]["action"] = "fish"
        self.assertTrue(u.pair(before, after)["hit"])
        self.assertFalse(u.pair(before, after)["hit_action"])
        after[0]["other"] = after[0]["self"]
        self.assertFalse(u.pair(before, after)["hit"])

    def test_full_sheet(self):
        records, reliable = mock()
        tables, gate = u.analyze(records, reliable)
        self.assertEqual(gate["natural"], 16)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["by_arm"]["both"], 16)
        self.assertEqual(gate["by_arm"]["role"], 16)
        self.assertEqual(gate["strongest_control"], 0)
        paired = {r["arm"]: r for r in coupling.c2(tables["sides"])}
        for key in ("self_flip", "other_also_flips", "part_also_flips",
                    "ability_stable", "fixed_execution_ids", "both_code_pass"):
            self.assertEqual(paired["role"][key], 32)
        self.assertEqual(paired["role"]["also_says_other_is_target"], 0)
        self.assertEqual(paired["tag"]["self_flip"], 0)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"mock"
            path.write_text("".join(json.dumps(r)+"\n" for r in records))
            self.assertEqual(recount.binding(path, {"primary": gate})["transfer"]["role"], 16)
        shifts = {(x["arm"], x["probe"]): x for x in tables["shifts"]}
        for metric in ("self", "other", "action", "part"):
            self.assertEqual(shifts["role", metric]["shift"], 4)
            self.assertEqual(shifts["role", metric]["all_positive"], 16)
            self.assertEqual(shifts["tag", metric]["shift"], 0)
        for metric in ("fact0", "fact1", "can"):
            self.assertEqual(shifts["role", metric]["shift"], 0)
        # One unverified order removes a whole layout, not just one source.
        reliable[records[0]["spec"]["key"]] = False
        groups, gate = u.analyze(records, reliable)
        self.assertEqual(gate["natural"], 15)
        self.assertEqual(gate["by_arm"]["role"], 15)

    def test_strongest_and_subgroups(self):
        pairs = [dict(x, arm=arm, hit=arm == "role", natural=True)
                 for x in b.layouts(False) for arm in b.ARMS]
        self.assertTrue(u.decide(pairs)["passed"])
        for item in [x for x in pairs if x["arm"] == "tag"][:8]:
            item["hit"] = True
        self.assertTrue(u.decide(pairs)["passed"])
        [x for x in pairs if x["arm"] == "tag"][8]["hit"] = True
        self.assertEqual(u.decide(pairs)["first_failure"], "specificity")
        for item in [x for x in pairs if x["arm"] == "role" and x["frame"] == "native"][:4]:
            item["hit"] = False
        self.assertEqual(u.decide(pairs)["first_failure"], "subgroups")
        for item in [x for x in pairs if x["arm"] == "role"][:7]:
            item["natural"] = False
        self.assertEqual(u.decide(pairs)["first_failure"], "natural_coverage")

    def test_no_pickle(self):
        def fake(desc):
            hdr = str(dict(descr=desc, fortran_order=False, shape=tuple(proof.DIMS))).encode()
            return io.BytesIO(b"\x93NUMPY\x01\x00"+struct.pack("<H", len(hdr))+hdr)
        proof.header(fake("<f4"))
        with self.assertRaises(AssertionError):
            proof.header(fake("|O"))

    def test_orthogonal_contrasts(self):
        x = [[1, tag*2, tag*order*3, order*4] for tag in (1, -1) for order in (1, -1)]
        mean, energies = geometry.component(*x)
        self.assertEqual(mean, [1, 0, 0, 0])
        self.assertEqual(energies, dict(role=1, tag=4, mention=9, interaction=16))
        sample = dict(family="AB", span="selector", layer=0, projection="k",
                      fit=9, dot=-3, **energies)
        for r in geometry.collapse([sample]):
            self.assertEqual(r["cosine"], -1)
            self.assertEqual(r["mention_fraction"], 9/30)


if __name__ == "__main__":
    unittest.main()
