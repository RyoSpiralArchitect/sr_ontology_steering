"""Layer-specific token equality includes all controls, both versions and the two separate recipients."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.phase3d.compact import composition as c


class Recombination(unittest.TestCase):
    def test_direction_and_capitalization(self):
        original = dict(output_ids=[10, 128009])
        other = dict(output_ids=[11, 128009])
        self.assertTrue(c.compare("K",original,other,original,other))
        self.assertFalse(c.compare("N",original,other,original,other))
        self.assertTrue(c.compare("N",original,original,other,other))
        self.assertFalse(c.compare("F",original,original,other,other))
        self.assertTrue(c.compare("A",original,original,original,original))
        self.assertFalse(c.compare("K",original,other,original,dict(output_ids=[11,13,128009])))

    def test_do_not_count_a_constant_as_a_switch(self):
        rows = [dict(route=k, changed=False, untied=True, aligned=True, opposite=True, logits=False)
                for k in c.WIDTHS.elements()]
        ref = dict(layout="test", source="clock", part="other", admitted=True, comparable=True, verified=False)
        self.assertTrue(c.inspect(rows,ref)["stable"])
        self.assertFalse(c.inspect(rows,ref)["active"])
        for x in rows:
            x.update(changed=x["route"] in "KN", opposite=x["route"] in "FA")
        self.assertTrue(c.inspect(rows,ref)["every_role"])
        self.assertFalse(c.inspect(rows,ref)["verified"])
        rows[0]["untied"] = False
        self.assertFalse(c.inspect(rows,ref)["stable"])
        with self.assertRaises(AssertionError):
            c.inspect(rows[:-1],ref)
