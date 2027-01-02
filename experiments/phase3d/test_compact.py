"""D4 request identities, counts and truth tables."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d import design as d
from experiments.phase3d.compact import masks as m
from experiments.phase3d.test_measure import fake


class Compact(unittest.TestCase):
    def test_runs(self):
        choice = dict(K="partner.free", N="legacy.name", F="legacy.word")
        d2 = [dict(spec=x) for x in d.schedule(choice, fake)]
        twin = [dict(spec=x) for x in d.schedule(choice | dict(K="partner.word"), fake)
                if x["route"] == "K"]
        all_keys = set()
        for stage in m.ARMS:
            records = m.original(d2, twin, stage)
            batches = m.schedule(choice, fake, stage)
            self.assertEqual(len(batches), m.SIZE[stage])
            for s, in batches:
                self.assertNotIn(s["key"], all_keys)
                all_keys.add(s["key"])
                self.assertEqual(records[s["key"]]["spec"], s | dict(arms=["base"]))
                if s["route"] == "K":
                    self.assertEqual(s["form"], "word" if s["phrase"] == "labeled" else "free")
        self.assertEqual(len(all_keys), 32*13)

    def test_windows(self):
        for side in "kv":
            left = {j for j in range(32) if m.sites("mid4", j, side) == ("exchange", "free")}
            right = {j for j in range(32) if m.sites("mid8", j, side) == ("exchange", "free")}
            self.assertEqual(left-right, {4, 5, 6, 7})
            self.assertEqual(right, set(range(8, 16)))


if __name__ == "__main__":
    unittest.main()
