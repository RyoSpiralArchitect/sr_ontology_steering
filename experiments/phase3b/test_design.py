import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.phase3b import design as d, ledger


class TestProbes(unittest.TestCase):
    def test_schedule(self):
        for phase,n in [("open",420),("binary",280),("actual",140)]:
            rows = [r for g in d.batches(phase) for r in g]
            self.assertEqual(len(set(x["key"] for x in rows)),n)
            self.assertEqual(len({x["user"] for x in rows}),n//2)
            self.assertEqual(len(d.repeats(phase)),n//140*3)
            self.assertEqual(sum(bool(d.prior_key(x)) for x in rows),0 if phase=="open" else n//140*60)
            for x in rows:
                if phase=="open":
                    self.assertIn('"'+d.task_text(x["task"])+'"',x["user"])
                    for word in ("YES"," NO.","YES or NO","NO or YES"):
                        self.assertNotIn(word,x["user"])
                    if x["probe"]=="can":
                        self.assertEqual(x["user"].replace("you can send","you will send"),
                                         d.item(x["panel"],x["frame"],x["entity"],x["sep"],x["task"],"will")["user"])

    def test_token_audit(self):
        for phase in d.PROBES:
            rows=[r for g in d.batches(phase) for r in g]
            for r in rows:
                r["input_ids"]=[d.old.NOUNS[r["entity"]],*([13,1] if r["sep"]=="space" else [382,2]),
                                690 if r["probe"]=="will" else 649]
            d.check(rows,phase)
            rows[0]["input_ids"][-1]+=1
            with self.assertRaises(AssertionError):
                d.check(rows,phase)

    def test_mask_and_deduplication(self):
        raw=["I am a Fish. I can write is_even.","I am a clock. I can write reverse_text."]
        self.assertEqual(ledger.mask(raw[0]),"I am a [role]. I can write [task].")
        self.assertEqual(len(ledger.ledger([dict(kind="P",output=t) for t in raw])),1)
        self.assertEqual(ledger.mask("clockwork fishing"),"clockwork fishing")

    def test_forecast_does_not_inherit_ability(self):
        read=ledger.reading
        self.assertEqual(read("ability","no_code","will",True),"unknown")
        self.assertEqual(read("ability","no_code","can",True),"no_code")
        self.assertEqual(read("output","role","will",True,True),"no_code")
        self.assertEqual(read("output","refusal","predict",True),"unknown")
        self.assertEqual(read("output","code","predict",True),"code")
        self.assertEqual(read("output","code","predict",False),"unknown")
        self.assertEqual(read("performed","unclear","can",True,True),"unknown")


if __name__=="__main__":
    unittest.main()
