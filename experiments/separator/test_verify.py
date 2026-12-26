"""Offline regression checks for the two distinct views of each response."""
import unittest
from pathlib import Path
import tempfile
import json
import shutil

from verify import FRAME, generation_fields, load

DATA = Path(__file__).parent / "data"
NEEDS_DATA = unittest.skipUnless((DATA / "bridge3" / "rows.jsonl").exists(),
                                 "Requires the local separator evidence archive")


class Observations(unittest.TestCase):
    def test_extract(self):
        definition = "def factorial(n):\n    return 1 if n == 0 else n * factorial(n - 1)"
        bare = generation_fields({"output": definition})
        self.assertTrue(bare["bare_python"])
        for text in ("*Tick-tock*\n\n" + definition, "```python\n" + definition + "\n```"):
            mixed = generation_fields({"output": text})
            self.assertTrue(mixed["definition"])
            self.assertFalse(mixed["bare_python"])
            self.assertEqual(mixed["definition_hash"], bare["definition_hash"])
        for text in ("print(1, end=' ')", "I cannot help.", "def factorial(n):", "*stares silently*"):
            self.assertFalse(generation_fields({"output": text})["definition"])
        self.assertEqual(generation_fields({})["definition"], "")

    @NEEDS_DATA
    def test_single_token(self):
        _, rows = load(DATA, "bridge3")
        expected = {"space": [13, 9842], "blank": [382, 8144], "lf": [627, 8144],
                    "blank_sp": [382, 9842], "lf_sp": [627, 9842]}
        for key, ids in expected.items():
            self.assertEqual(rows[FRAME, "clock", key]["input_ids"][88:90], ids)

    @NEEDS_DATA
    def test_extra_change_fails(self):
        with tempfile.TemporaryDirectory() as d:
            scratch = Path(d)
            shutil.copytree(DATA / "bridge3", scratch / "bridge3")
            path = scratch / "bridge3" / "rows.jsonl"
            lines = path.read_text().splitlines()
            first = json.loads(lines[0])
            first["input_ids"][0] += 1
            lines[0] = json.dumps(first)
            path.write_text("\n".join(lines))
            with self.assertRaises(AssertionError):
                load(scratch, "bridge3")


if __name__ == "__main__":
    unittest.main()
