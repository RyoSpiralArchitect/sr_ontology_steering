"""One comparison must work within a single source, even if the other gives a complementary example."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3d.compact import local


class SameSource(unittest.TestCase):
    def test_strict_on_one_side_only(self):
        ref = dict(joint_eligible=True, unchanged_controls=True)
        a, b, union = ref | dict(kinds_only=True), ref | dict(names_only=True), ref | dict(joint_hit=True)
        self.assertTrue(local.comparison(a,b,union,True)["verified"])
        self.assertFalse(local.comparison(a,b,union | dict(joint_eligible=False),True)["observed"])
        bad = local.comparison(a,b,union,False)
        self.assertTrue(bad["observed"])
        self.assertFalse(bad["verified"])
        self.assertFalse(bad["admitted"])

    def test_no_splicing_across_people(self):
        ref = dict(joint_eligible=True, unchanged_controls=True)
        data = []
        for source in ("clock","fish"):
            a = ref | dict(kinds_only=source=="clock")
            b = ref | dict(names_only=source=="fish")
            values = local.comparison(a,b,ref | dict(joint_hit=True),True)
            data.append(dict(source=source,panel="local",part="selected",layout="one",**values))
        counts = {x["unit"]:x for x in local.aggregate(data) if x["part"]=="selected"}
        self.assertEqual(counts["both_sources"]["kinds_only"],1)
        self.assertEqual(counts["both_sources"]["names_only"],1)
        self.assertEqual(counts["both_sources"]["verified"],0)
        self.assertEqual(counts["reciprocal"]["verified"],0)
