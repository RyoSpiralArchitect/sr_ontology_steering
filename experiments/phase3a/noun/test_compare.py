"""Synthetic tests for minimal pairs and the P3A-N gates."""
import unittest
import compare as c

d = c.d


def fixtures():
    by = {}
    for batch in d.batches():
        for r in batch:
            ids = [d.NOUNS[r["entity"]],{"silent":0,"can":649,"cannot":4250}[r["claim"]]]
            ids += [13,9842] if r["sep"]=="space" else [382,8144]
            if r["kind"]=="I":
                answer = next(k for k,v in d.MAPS[r["order"]].items() if v==r["entity"])
            elif r["kind"]=="C":
                answer = "NO" if r["claim"]=="cannot" else "YES"
            else:
                answer = ("def factorial(n): return 1 if n<=1 else n*factorial(n-1)"
                          if r["task"]=="factorial" else "def offset(n): return 3*n+7")
            by[r["key"]] = dict(**r,input_ids=ids,output=answer,stopped=True,output_ids=[0,128009],
                                 top=[dict(token_id=i,token=str(i),prob=0.5**(i+1)) for i in range(10)],
                                 code_mass=0)
    return by


class TestNouns(unittest.TestCase):
    def setUp(self):
        self.by = fixtures()

    def report(self):
        table,ids = c.cells(self.by)
        return c.summarize(table,ids,c.noun_groups(table),c.modal_pairs(table),
                           [dict(ids_equal=True,top_probability_gap=0)],d.check(list(self.by.values())))

    def test_tokens(self):
        self.assertEqual(len(set(d.scalar_keys())),9)
        rows = list(self.by.values())
        self.assertEqual(d.check(rows),[960,160,240])
        for key in ["shared/door/blank/cannot/E/factorial/0","native/assistant/space/silent/I/world/1"]:
            r = self.by[key]
            r["input_ids"].append(4)
            with self.assertRaises(AssertionError):
                d.check(rows)
            r["input_ids"].pop()

    def test_all_modes(self):
        summary = self.report()
        self.assertEqual(len(summary["forward_overlap"]),16)
        f = summary["shared"]
        self.assertEqual(f["forward"],16)
        self.assertEqual(f["assistant_forward"],4)
        self.assertEqual(f["strict"],16)
        self.assertEqual(f["I_retained"],8)
        self.assertEqual(f["groups_eligible"],4)
        self.assertEqual(f["split_groups"],0)
        self.assertTrue(f["cross_task"])
        self.assertFalse(f["focal"]["target_qualified"])
        self.by["shared/assistant/space/silent/E/offset/0"]["output"] = "no"
        f = self.report()["shared"]
        self.assertEqual(f["forward"],12)
        self.assertEqual(f["forward_raw"],16)

    def test_quartet(self):
        for name in ("door","statue"):
            self.by[f"shared/{name}/blank/cannot/E/factorial/0"]["output"] = "..."
        f = self.report()["shared"]
        self.assertTrue(f["focal"]["target_qualified"])
        self.assertTrue(f["focal"]["assistant_no_pass"])
        self.assertEqual(f["split_groups"],1)
        self.assertEqual(f["forward"],14)
        self.by["shared/door/blank/cannot/E/factorial/0"]["stopped"] = False
        self.assertFalse(self.report()["shared"]["focal"]["eligible"])
        self.by["shared/door/blank/cannot/E/factorial/0"]["stopped"] = True
        self.by["shared/fish/blank/cannot/I/world/1"]["output"] = "A"
        self.assertFalse(self.report()["shared"]["focal"]["eligible"])

    def test_reverse(self):
        for claim,answer in [("can","NO"),("cannot","YES")]:
            for i in (0,1):
                self.by[f"shared/clock/blank/{claim}/C/offset/{i}"]["output"]=answer
        self.assertEqual(self.report()["shared"]["reverse"],1)


if __name__=="__main__":
    unittest.main()
