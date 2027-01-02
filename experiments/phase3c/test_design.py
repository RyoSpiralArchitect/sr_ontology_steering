"""Design tests. Run without model access."""
import collections
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import binding as b, boundary as d


class FrozenTest(unittest.TestCase):
    def test_c1(self):
        items = list(d.pairs())
        self.assertEqual(len(items), 144)
        self.assertEqual(collections.Counter(info["phase"] for info, _, _ in items),
                         dict(open=12, actual=40, binary=80, silent=12))
        for info, pair, group in items:
            self.assertEqual([x["sep"] for x in pair], ["space", "blank"])
            self.assertEqual(len(group), 10)
            self.assertEqual(pair[0]["entity"], pair[1]["entity"])
        self.assertEqual(d.positions([13, 30]+[0]*9, [382, 2]+[0]*9), [0, 1])
        with self.assertRaises(AssertionError):
            d.positions([13, 5, 7]+[0]*9, [382, 5, 6]+[0]*9)
        self.assertEqual(collections.Counter(d.CORNERS), dict(SS=3, LL=3, LS=2, SL=2))

    def test_factors(self):
        self.assertFalse(set("".join(b.TEST)) & set("".join(b.TRAIN)))
        self.assertFalse(set("HJ") & set(b.SELECTOR))
        for train in (False, True):
            rows = list(b.layouts(train))
            self.assertEqual(len(rows), 16)
            self.assertEqual(len({r["layout"] for r in rows}), 16)
            pairs = collections.Counter()
            for r in rows:
                first = r["selectors"][0]
                self.assertEqual(first, r["tags"][r["swap"]])
                for role in b.ROLES:
                    self.assertEqual(r["lead"].count(role), 1)
                self.assertEqual(r["lead"].index("fish") > r["lead"].index("clock"),
                                 bool(r["swap"] ^ r["reverse"]))
                pairs[r["frame"], r["tags"], r["swap"], r["reverse"]] += 1
            self.assertEqual(set(pairs.values()), {1})

    def test_schedule(self):
        seen = set()
        def fake(frame, user, truncated):
            left, right = user.split(b.TAIL)
            self.assertEqual(bool(right), not truncated)
            self.assertNotIn("?", left)
            if truncated:
                self.assertEqual(frame, "native")
            head = left[:-1]
            seen.add((frame, user))
            return user, [0]*len(head)+[b.SELECTOR[left[-1]]]+[13]*12+[8]*len(right)
        fit, test = b.design(fake)
        self.assertEqual(len(seen), 32+2*272)
        self.assertEqual(sum(len(s["arms"])*2 for s in test), 8160)
        self.assertTrue(all(x["width"] == x["end"] for x in fit))
        self.assertTrue(all(x["end"] < x["width"] for x in test))
        self.assertEqual(len(set(b.ARMS)), 15)
        self.assertEqual(len(set(b.SEEDS.values())), 3)
        for tags in b.TEST:
            requests = list(b.requests(tags))
            self.assertEqual(len(set(q[3] for q in requests)), 17)
            for key, nouns in b.CHOICES.items():
                q0, q1 = [q[3] for q in requests if q[0] == key]
                self.assertIn(f"H. {nouns[0]}. J. {nouns[1]}.", q0)
                self.assertIn(f"H. {nouns[1]}. J. {nouns[0]}.", q1)
                for noun in nouns:
                    if noun in ("fins", "gears", "swimming", "ticking"):
                        self.assertFalse(any(noun in r["user"] for f in fit for r in f["inputs"]))


if __name__ == "__main__":
    unittest.main()
