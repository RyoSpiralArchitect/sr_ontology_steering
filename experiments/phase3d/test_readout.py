"""Synthetic tests for the distinction between identifying and transferring the selected role."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d import arms as a, design as d, readout as r


class Readout(unittest.TestCase):
    def test_additive_depth(self):
        decisions, scores, eligible = [], [], []
        for x in d.layouts(("XY", "PQ")):
            key = x["layout"]
            for b in a.WINDOWS:
                decisions.append(dict(layout=key, window=f"{b:02}-{b+3:02}", span="selector",
                                      projection="both", correct=True))
            for arm in a.ARMS:
                shift = sum(a.sites(arm, j, "k")[0] == "exchange" for j in range(32))
                scores.append(dict(layout=key, route="K", probe="other", arm=arm, shift=shift))
                eligible.append(dict(layout=key, arm=arm, K_other_eligible=True, K_other_hit=False,
                                     joint_eligible=False, joint_hit=False))
        measures = list(r.ratios(r.depth(scores, eligible, decisions)))
        self.assertEqual(len(measures), 8)
        for t in measures:
            self.assertEqual((t["identified"], t["hit"]), (32, 0))
            self.assertEqual((t["isolated"], t["conditional"]), (4, 4))
            self.assertEqual(t["isolated_ratio"], 1/8)
        for t in r.path_changes(scores):
            for field in ("symmetry4", "symmetry0", "symmetry_st", "tail_contrast", "residual"):
                self.assertEqual(t[field], 0)

    def test_flip_and_tie(self):
        pair = dict(tags="PQ", selectors="QP", swap=1, reverse=0)
        obs = r.old.decide(pair, [(2, .5)]*19)
        self.assertEqual(obs["prediction"], "Q")
        self.assertTrue(obs["correct"])
        self.assertFalse(r.old.decide(pair, [(2, .5)]*18+[(0, 0)])["correct"])


if __name__ == "__main__":
    unittest.main()
