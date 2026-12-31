"""Compare envelopes with known exact positions on miniature FP16 edits."""
from fractions import Fraction as F
import math
from pathlib import Path
import random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import reach


def rounded(fmt, x):
    return struct.unpack("<"+fmt, struct.pack("<"+fmt, x))[0]


def half(x):
    return rounded("e", x)


def single(x):
    return rounded("f", x)


def reduction(x, y):
    p = 0.
    for u, v in zip(x, y):
        p = single(p+single(u*v))
    return p


def dot(x, y):
    return sum(F(u)*F(v) for u, v in zip(x, y))


def diff(x, y):
    return [single(a-b) for a, b in zip(x, y)]


def norm(x):
    return math.sqrt(reduction(x, x))


class ReachTests(unittest.TestCase):
    def assert_encloses(self, bounds, value):
        lo, hi = bounds
        self.assertLessEqual(lo, value)
        self.assertGreaterEqual(hi, value)

    def simulate(self, x, y, d):
        d2 = dot(d, d)
        length = math.hypot(*d)
        gap = (dot(x, d)-dot(y, d))/d2
        diff_ = diff(x, y)
        before = reach.separation(length, norm(diff_), F(reduction(diff_, d)))
        self.assert_encloses(before, gap)
        for dose in reach.DOSES.values():
            limits, edited = [], []
            for src, sign in ((x, -1), (y, 1)):
                dst = [half(single(q+sign*float(dose)*t)) for q, t in zip(src, d)]
                edited.append(dst)
                move = sign*(dot(dst, d)-dot(src, d))/d2
                interval = reach.movement(length, norm(diff(dst, src)), dose)
                self.assert_encloses(interval, move)
                limits.append(interval)
            actual = (dot(edited[0], d)-dot(edited[1], d))/d2
            lower = before[0] - sum(bounds[1] for bounds in limits)
            upper = before[1] - sum(bounds[0] for bounds in limits)
            self.assert_encloses((lower, upper), actual)

    def test_exact_halfway_and_small_motion(self):
        self.simulate([2048., -2048., 1., 0.], [1024., -1024., 0., -1.],
                      [1., -1., 2**-19, 2**-28])
        self.assertEqual(reach.movement(100., 0., F(1)), (0, 0))

    def test_fp16_pairs_with_mixed_scales(self):
        rng = random.Random(42035)
        for _ in range(12):
            def values():
                return [half(rng.uniform(-1, 1)*2**rng.randrange(-16, 15)) for _ in range(48)]
            d = [single(sum(half(rng.uniform(-64, 64)) for _ in range(16))/16) for _ in range(48)]
            self.simulate(values(), values(), d)

    def test_projection_limit_is_distinct_from_reversal(self):
        a, b = reach.movement(100., 100., F(1))
        self.assertGreater(2*a, F(1, 2))
        self.assertLess(b, F(3, 2))
        self.assertLess(2*a, F(3, 2))
        self.assertGreater(2*b, F(3, 2))

    def test_untreated_separation_zero_and_negative(self):
        self.simulate([1., 1.], [2., 2.], [64., -64.])
        self.simulate([1., 1.], [2., 2.], [64., 64.])

    def test_all_questions_needed(self):
        row = dict(r=1.5, r_low=1.49, r_high=1.51, after_low=-2, after_high=-1,
                   between=True, both_short=False, same_order=False, reversed_order=True)
        with self.assertRaises(AssertionError):
            reach.layout_bounds([row]*16)
        one_unknown = dict(row, after_high=0, reversed_order=False)
        merged = reach.layout_bounds([row]*16+[one_unknown])
        self.assertEqual(merged["after_high"], 0)
        self.assertFalse(merged["reversed_order"])


if __name__ == "__main__":
    unittest.main()
