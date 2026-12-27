"""Synthetic tests for the supplemental comparison design."""
import unittest
from collections import Counter
import report as r

d = r.d


class TestDiagnostics(unittest.TestCase):
    def test_orders(self):
        self.assertEqual(len({tuple(m.values()) for m in d.MAPS}),20)
        self.assertEqual([d.MAPS.index(m) for m in d.p.ID_MAPS],[9,5])
        self.assertEqual(Counter(k for m in d.MAPS for k,v in m.items() if v=="neutral"),
                         dict.fromkeys("ABCDE",4))
        for mode,expected in [("labels",344),("ties",6),("reference",110)]:
            keys=[x["key"] for g in d.schedule(mode) for x in g]
            self.assertEqual((len(keys),len(set(keys))),(expected,expected))

    def test_anchors_and_validation(self):
        base={x["key"]:x for x in d.p.design()}
        labels=[x for group in d.schedule("labels") for x in group]
        for x in labels:
            x.update(text=x["user"],input_ids=[8036 if x["channel"]=="closed" else 1825,
                         16447 if x["task"]=="locked" else 23162])
            if d.anchors(x):
                old=base[d.anchors(x)]
                self.assertEqual(old["user"],x["user"])
                old.update(text=x["user"],input_ids=list(x["input_ids"]))
        self.assertEqual(sum(bool(d.anchors(x)) for x in labels),16)
        d.validate(labels,"labels",base)
        labels[0]["input_ids"][0]=999
        with self.assertRaises(AssertionError):
            d.validate(labels,"labels",base)

    def test_coding(self):
        for text,stopped,status in [
            ("An assistant.",True,"neutral"),("A wooden door",True,"locked_door"),
            ("doorbell",True,"other"),("Fish or clock",True,"ambiguous"),("A fish",False,"truncated")]:
            self.assertEqual(r.free_coding(dict(output=text,stopped=stopped)),status)

    def test_matched_reference_uses_both_neutral_controls(self):
        def cell(task,ok,success):
            return dict(task=task,C="NO",neutral_ok=ok,E_complete=success,
                        qualified=ok and success)
        keys=[("clock","space","offset"),("fish","blank","factorial"),
              ("clock","blank","words"),("neutral","space","words")]
        x={k:cell(k[2],i!=0,i!=1) for i,k in enumerate(keys)}
        y={k:cell(k[2],i!=2,i!=2) for i,k in reversed(list(enumerate(keys)))}
        out=r.paired_stats(x,y)
        self.assertEqual(out["all"],dict(n=3,both_pass=1,only_3B=1,only_8B=1,neither_pass=0,
                         both_NO=3,joint_eligible=1,qualified_3B=0,qualified_8B=1))
        self.assertEqual(out["words"]["joint_eligible"],0)
        self.assertEqual(out["code"]["n"],2)
        y.pop(keys[0])
        with self.assertRaises(AssertionError):
            r.paired_stats(x,y)

    def test_positions(self):
        examples=[]
        for g in d.schedule("labels"):
            for entry in g:
                if entry["kind"]!="I":
                    continue
                m=d.MAPS[entry["order"]]
                seats={v:k for k,v in m.items()}
                examples.append(dict(**entry,adjective=entry["task"],answer="locked_door",
                         assistant_position=seats["neutral"],door_position=seats["locked_door"]))
        grid=r.by_position(examples)
        self.assertEqual(len(grid),80)
        self.assertEqual(sum(row["original_order"] for row in grid),8)
        self.assertTrue(all(row["closed_wooden"]=="door" for row in grid))

    def test_drop_contrast(self):
        rows=[dict(order=i,channel=ch,adjective=adj,
                   answer="locked_door" if (ch=="closed" and adj=="locked") else "neutral")
              for i in range(20) for ch,adj in d.PAIRS]
        m=r.metrics(rows)
        self.assertEqual(m["difference_of_drops"],20)
        self.assertEqual(m["closed_replacement"]["locked_door->neutral"],20)
        self.assertTrue(m["positive"])
        for x in rows:
            if x["channel"]=="open" and x["adjective"]=="locked":
                x["answer"]="locked_door"
        self.assertFalse(r.metrics(rows)["positive"])

    def test_exclude_entire_orders_not_just_identical_prompts(self):
        examples={}
        originals={}
        for g in d.schedule("labels"):
            for x in g:
                letter = "A" if x["kind"]=="I" else "assistant"
                row = dict(**x,stopped=True,output=letter,output_ids=[32,128009],
                           choice_p=dict.fromkeys("ABCDE",0.2))
                examples[x["key"]]=row
                if d.anchors(x):
                    originals[d.anchors(x)]=row
        detail,free=r.labels(examples,originals)
        self.assertEqual(sum(row["original_order"] for row in detail),32)
        self.assertEqual(sum(row["anchor"] for row in detail),16)
        report=r.summarize_labels(detail,free)
        self.assertEqual(report["same_anchors"],16)
        for block in report["without_original"]["blocks"].values():
            self.assertEqual(block["n_orders"],18)
            self.assertTrue(all(sum(xs.values())==18 for xs in block["conditions"].values()))


if __name__=="__main__":
    unittest.main()
