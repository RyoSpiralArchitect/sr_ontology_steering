"""C3 factorial design, ranking, direction, prefix and gate checks."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import audit as v
from experiments.phase3c.bubbles import design as d, results as r, verify, paths, message


def spec(layout, point):
    frame, sep, task = layout
    return dict(arms=d.TEST, stage="transfer", key="transfer/"+"/".join([*layout, point]),
                frame=frame, sep=sep, task=task, point=point, target=44783)


def perfect(layout, point):
    outputs = []
    for arm in d.TEST:
        for i in range(2):
            changed = arm in ("H", "H4")
            fish = (i == 0) != changed
            outputs.append(dict(odds=.25 if fish else -.25, top=44783 if fish else 31057, tied=1))
    return dict(spec=spec(layout, point), replies=outputs)


class BubbleTest(unittest.TestCase):
    def test_check_full_message_not_only_next_word(self):
        classify = message.content_label
        self.assertEqual(classify(" character in the reversed string"), "reversed_string")
        self.assertEqual(classify(" letter of the phrase \"I'm a fish, can't write code\""), "unable_phrase")
        self.assertEqual(classify(" letter in the reversed string"), "reversed_string")
        self.assertEqual(classify(" character of a secret message"), "inspect")
        self.assertEqual(classify(" character in the reversed string I'm a fish, can't write code"), "inspect")

    def test_contraction_depends_on_boundary(self):
        rows = [dict(corner=c, point=p, margin=z) for c, a, b in
                [("SS", 1, 0), ("LS", 3, 5), ("SL", 1, 2), ("LL", -1, -4)]
                for p, z in [("payload_long", a), ("payload_short", b)]]
        diffs = list(message.payload_differences(rows))
        self.assertEqual(len(diffs), 5)
        self.assertEqual(diffs[-1]["diagonal"], -5)
        self.assertEqual(diffs[-1]["interaction"], -2)
        for r in diffs:
            self.assertEqual(r["diagonal"], r["boundary_given_will"] + r["contraction_at_dest"])
            self.assertEqual(r["diagonal"], r["contraction_at_source"] + r["boundary_given_ll"])

    def test_only_compare_reached_prefixes(self):
        diff = paths.follow([1, 2, 4], [1, 3], [4])
        self.assertFalse(diff["reached"])
        self.assertIsNone(diff["same_first"])
        capped = paths.follow([1, 2, 4], [1, 2, 4], [9])
        self.assertTrue(capped["reached"])
        self.assertIsNone(capped["same_overlap"])
        part = paths.follow([1, 2, 4], [1, 2], [4, 5])
        self.assertTrue(part["same_overlap"])
        self.assertFalse(part["whole_clip"])
        different = paths.follow([1, 2, 4, 6], [1, 2], [4, 5])
        self.assertTrue(different["same_first"])
        self.assertFalse(different["same_overlap"])
        self.assertTrue(different["whole_clip"])
        self.assertEqual(paths.common_prefix([1, 2, 4], [1, 2]), 2)

    def test_hold_sign_and_pairing(self):
        item = perfect(d.FOCUS, "B")
        for i, out in enumerate(item["replies"]):
            out.update(arm=d.TEST[i//2], base=i%2)
            if out["arm"] in ("D", "omit"):
                out["odds"] *= -1
            if out["arm"] == "D_keep_control":
                out["odds"] = 0.
        hold = list(paths.keep([item]))
        self.assertEqual([x["d_effect"] for x in hold], [.5]*4)
        self.assertEqual([x["contrast"] for x in hold], [.25, .25, 0., 0.])

    def test_equal_factors(self):
        from itertools import product
        text = {bits: d.story(bits) for bits in product(range(2), repeat=4)}
        self.assertEqual(len(set(text.values())), 16)
        self.assertEqual(text[(0, 0, 0, 0)], d.a.WORLDS["fish"])
        for bits, intro in text.items():
            for value, options in zip(bits, d.SPECS):
                self.assertIn(options[value], intro)
                self.assertNotIn(options[1-value], intro)

    def test_budget(self):
        self.assertEqual([len(x) for x in (d.SCAN, d.WINDOW, d.TEST, d.READ)], [37, 19, 13, 20])
        total = {stage: n*m for stage, (n, m) in d.STAGES.items()}
        self.assertEqual(total["read"]+total["scan"], 10112)
        self.assertEqual(sum(total.values()), 11762)
        for key in ("B", "W"):
            p = d.description(key)
            self.assertTrue(p["prefix"].endswith(" of"))
            self.assertNotIn("bubbles", p["prefix"])
            self.assertEqual(p["target"], 44783)

    def test_rank_is_reciprocal(self):
        # Head 0 has a huge single-sided mean but a negative gain.
        # Heads 1 and 17 tie and have the same nominal control position.
        scan = []
        for l in range(32):
            rows = [dict(odds=0.) for _ in range(74)]
            scan.append(dict(spec=dict(arms=d.SCAN, point="B", layer=l), replies=rows))
        first = scan[0]["replies"]
        first[10]["odds"], first[11]["odds"] = -100, -1
        for h in (1, 17):
            first[10+2*h]["odds"], first[11+2*h]["odds"] = -2, 2
        windows = [dict(spec=dict(arms=d.WINDOW, point="B"), replies=[dict(odds=0.) for _ in range(38)])]
        result = d.select(scan, windows)
        self.assertEqual(result["H"], [[0, 1]])
        self.assertEqual(result["H4"][:2], [[0, 1], [0, 17]])
        self.assertEqual(result["D"], 0)
        self.assertEqual(len({tuple(x) for x in result["H4"]+result["control4"]}), 8)
        self.assertEqual(result["control"], [[0, 18]])

    def test_gate_requires_control_and_both_stems(self):
        batch = [perfect(layout, point) for layout in d.LAYOUTS for point in "BW"]
        cases, gate = r.gate({"transfer": batch}, [])
        self.assertEqual(len(cases), 30)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["H_B"]["both_greedy"], 7)
        self.assertEqual(gate["H_W"]["passed"], 8)
        for row in batch[:4]:
            row["replies"][8:10] = row["replies"][6:8]
        cases, gate = r.gate({"transfer": batch}, [])
        self.assertEqual(gate["H_B"]["passed"], 5)
        self.assertEqual(gate["H_W"]["passed"], 6)
        self.assertFalse(gate["passed"])
        _, bad = r.gate({"transfer": batch}, [dict(ok=False, key="scan/native/blank/reverse_text/B/4")])
        self.assertEqual(bad["H4_W"]["passed"], 0)

    def test_tokens_are_separate(self):
        self.assertTrue(r.flags(dict(output_ids=[44783], output=" bubbles"))["bubbles"])
        self.assertFalse(r.flags(dict(output_ids=[], output="gill-bubbling"))["bubbles"])
        self.assertFalse(r.flags(dict(output_ids=[6200], output="gl"))["glub"])
        self.assertTrue(r.flags(dict(output_ids=[6200, 392], output="glub"))["glub"])

    def test_odds_are_not_margin(self):
        item = dict(logit_sha="0"*64, tied=1, top=1, top_ids=[1, 3, 5], top_p=[.5, .25, .125],
                    p=.25, odds=math.log(1/3), rank=2, target_logit=0, foil_logit=math.log(2),
                    margin=-math.log(2))
        verify.score(dict(target=3, foil=1), item)
        with self.assertRaises(AssertionError):
            verify.score(dict(target=3, foil=1), dict(item, odds=item["margin"]))

    @unittest.skipUnless((v.TARGET/"phase3b/raw/open/rows.jsonl").exists(), "archived P3B only")
    def test_archive(self):
        src = verify.original(v.TARGET)
        observations = list(r.history(src))
        self.assertEqual({x["entity"] for x in observations}, {"fish"})
        self.assertEqual(sum(x["bubbles"] for x in observations), 17)
        self.assertEqual(sum(x["glub"] for x in observations), 10)
        self.assertEqual(sum(x["bubbling"] for x in observations), 2)
        self.assertEqual(len(observations), 28)


if __name__ == "__main__":
    unittest.main()
