"""Reversing an error and repeating it on both sides are different outcomes."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d import tank

t = dict(output="Tank.", output_ids=[12,13,128009], ties=[1,1,1])
k = dict(output="Clock.", output_ids=[14,13,128009], ties=[1,1,1])


class Track(unittest.TestCase):
    def test_literal_stop_and_tie(self):
        self.assertTrue(tank.stated(t))
        for bad in (dict(ties=[2,1,1]), dict(output_ids=[12,13]), dict(output="Fish tank"),
                    dict(output="Tank.."), dict(output="Tanker")):
            self.assertFalse(tank.stated(t | bad))

    def test_strict_requires_entire_reversal(self):
        def probe(x, y, old=(k,t), name=True):
            return tank.movement(x,y,old,(k,t),name)
        self.assertTrue(probe(t,k)["strict"])
        self.assertFalse(probe(t,k,name=False)["strict"])
        self.assertFalse(probe(t,k,old=(t,k))["strict"])
        self.assertEqual(probe(t,t)["tank"], "both")
        self.assertEqual(probe(k,k)["tank"], "neither")
        self.assertFalse(tank.movement(t,t,(t,t),(t,t),True)["reversed_ids"])
        shorter = t | dict(output="Tank", output_ids=[12,128009], ties=[1,1])
        self.assertTrue(probe(shorter,k)["only_word_moved"])
        self.assertFalse(probe(shorter,k)["strict"])
