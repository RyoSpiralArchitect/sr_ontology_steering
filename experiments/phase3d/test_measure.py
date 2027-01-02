from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import binding as old
from experiments.phase3d import design as d, score as s


def fake(frame, text):
    lead, query = text.split(old.TAIL)
    prefix = [ord(c)+4000 for c in frame+lead[:-1]]
    suffix = [13]+[14]*27+[13]
    return text, prefix+[d.LETTERS[lead[-1]]]+suffix+[ord(c) for c in query]+[6]*6


def perfect(spec):
    replies = []
    for i, base in enumerate(spec["inputs"]):
        mapping = dict(zip(spec["selected"], ("fish", "clock")))
        role = mapping[base["tag"]]
        other = next(k for k in mapping if k != base["tag"])
        q, kind = spec["probe"], spec["route"]
        item = base["tag"] if q == "self" else other
        t = {"N": item, "K": mapping[item], "A": "7",
             "P": "fins" if role == "fish" else "gears"}.get(kind)
        if kind == "F":
            t = mapping[spec["alphabet"][int(q == "second")]]
        if kind == "L":
            seq = [base["tag"], other]
            if q == "list_kind":
                seq = [mapping[x] for x in seq]
            t = ", ".join(seq[::-1] if spec["order"] else seq)
        if spec["form"] == "letter":
            t = "H" if "H. a "+t+"." in spec["question"] else "J"
        replies.append(dict(arm="base", base=i, output=t, ties=[1, 1], stopped=True, tied=1))
    return dict(spec=spec, replies=replies)


class Measure(unittest.TestCase):
    def test_calendar(self):
        rows = d.schedule(None, fake)
        self.assertEqual(len(rows), 1600)
        self.assertEqual(len({y["user"] for x in rows for y in x["inputs"]}), 1600)
        self.assertEqual(len({(x["frame"], y["user"]) for x in rows for y in x["inputs"]}), 3200)
        self.assertEqual(Counter(x["route"] for x in rows), dict(K=576, F=576, N=384, L=64))
        packed = d.pack(rows)
        self.assertEqual(sum(map(len, packed)), len(rows))
        for batch in packed:
            self.assertLessEqual(len(batch), d.MAX_PAIRS)
            self.assertEqual(len({item["width"] for item in batch}), 1)

    def test_previous_prompts_and_crosses(self):
        old_rows = list(old.layouts(False))
        new = list(d.layouts(("XY", "PQ")))
        self.assertEqual(len(new), 32)
        self.assertEqual(len({x["lead"] for x in new}), 16)
        overlap = [x for x in new if (x["phrase"] == "called") == (x["alphabet"] == "XY")]
        for x, y in zip(overlap, old_rows):
            self.assertEqual(x["lead"], y["lead"])
            self.assertEqual(x["selected"], y["selectors"])
            self.assertEqual(x["frame"], y["frame"])
            for p, o, _, q, _ in old.requests(x["alphabet"]):
                if p in ("self", "other", "fact0", "fact1"):
                    probe = {"fact0": "first", "fact1": "second"}.get(p, p)
                    self.assertEqual(d.ask(x, "legacy", "letter", probe, o), q)

    def test_full_selection(self):
        data = [perfect(r) for r in d.schedule(None, fake)]
        tables, chosen = s.calibrate(data)
        self.assertEqual(chosen, dict(K="legacy.free", F="legacy.free", N="legacy.name"))
        self.assertTrue(all(x["complete"] == 16 for x in tables["ranking"]))
        self.assertTrue(all(x["joint_correct"] for x in tables["selected"]))
        one = data[0]["replies"][1]
        one["ties"][-1] = 2
        self.assertEqual(s.calibrate(data)[1]["K"], "legacy.word")

    def test_no_implicit_repair(self):
        spec = d.schedule(None, fake)[0]
        def call(t, **kwargs):
            return s.decode(spec, dict(output=t, stopped=True, ties=[1,1]) | kwargs)
        self.assertEqual(call(" A Fish. "), "fish")
        for t in ("fish and clock", "F", "M", "fish!!!", "Tuna", ""):
            self.assertIsNone(call(t))
        self.assertIsNone(call("clock", stopped=False))
        self.assertIsNone(call("clock", ties=[1, 2]))
        spec.update(route="L", probe="list_kind", form="list", order=1)
        self.assertEqual(call("Clock, fish!"), "fish,clock")
        self.assertIsNone(call("fish clock"))
        self.assertIsNone(call("fish, clock, fish"))

    def test_perfect_and_wrong_world(self):
        rows = d.schedule(dict(K="lookup.word", N="partner.choice", F="legacy.free"), fake)
        self.assertEqual(len(rows), 608)
        data = [perfect(x) for x in rows]
        probes = list(s.reduce_probes(s.points(data)))
        paired = list(s.paired(s.units(probes)))
        self.assertEqual(s.coverage(paired)["strict"]["complete"], 32)
        for part in data:
            if part["spec"]["route"] not in ("F", "A"):
                a, b = part["replies"]
                a["output"], b["output"] = b["output"], a["output"]
        after = list(s.paired(s.units(s.reduce_probes(s.points(data)))))
        self.assertTrue(all(r["strict_wanted"] and not r["joint_correct"] for r in after))
        for part in data:
            if part["spec"]["route"] == "F":
                for x in part["replies"]:
                    x["output"] = "clock"
        broken = list(s.paired(s.units(s.reduce_probes(s.points(data)))))
        self.assertTrue(all(r["K_wanted"] and r["N_wanted"] and not r["joint_wanted"] for r in broken))
