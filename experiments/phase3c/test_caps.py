"""Independent arithmetic and state checks for the optional K/V norm envelope."""
from fractions import Fraction as F
import math
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.phase3c import cap_effects as ce, projection_caps as pc, reach


def rounded(fmt, x):
    return struct.unpack("<"+fmt, struct.pack("<"+fmt, x))[0]


class CapTests(unittest.TestCase):
    def test_reduction_envelope_across_the_half_grid(self):
        # Both endpoints and every finite nonnegative half-precision ratio.
        p = 11/12
        self.assertLess((2*p)**12, 2047)
        self.assertLess(4096**(1/11), 2.14)
        for bits in range(0x3c01):
            x = struct.unpack("<e", struct.pack("<H", bits))[0]
            m = min((1+2**-11)*(1+x), 1+2*x)
            self.assertLessEqual(m, (1+x**p)**(1/p)+2e-15)
            self.assertLessEqual(rounded("e", 1.+x), m)

    def test_both_signs_all_finite_halves(self):
        # Include ties, subnormals, and exponent transitions. Choosing
        # a step of 0.125 keeps even the largest input finite.
        for bits in range(0x7c00):
            x = struct.unpack("<e", struct.pack("<H", bits))[0]
            for y in (x, -x):
                actual = rounded("e", rounded("f", y+0.125))
                observed = abs((actual-y)-0.125)
                limit = ((1+2**-24)*(1+2**-11)-1)*(abs(y)+0.125)+2**-25
                self.assertLessEqual(observed, limit)

    def test_original_and_extra_bounds(self):
        for d in (1, 50, 100):
            for m in reach.DOSES.values():
                for x in (100, 2048, 32000):
                    for sign in (-1, 1):
                        z = rounded("e", rounded("f", x+sign*float(m)*d))
                        a = sign*(z-x)
                        low, high = ce.movement(d, abs(a), m, x)
                        coarse, upper = reach.movement(d, abs(a), m)
                        truth = F(a)/d
                        self.assertTrue(coarse <= low <= truth <= high <= upper)

    def test_midpoint_differs_from_donor(self):
        group = [dict(r_low=1.4, r_high=1.6, fish_low=0.9, clock_low=0.95,
                      fish_high=1.0, clock_high=1.0, after_low=-0.6, after_high=-0.25)]*17
        summary = ce.events(group)
        self.assertEqual(summary["order"], "reversed")
        self.assertEqual(summary["midpoint"], "both_beyond")
        self.assertEqual(summary["donor"], "both_short")

    def test_count_all_64_matrices_and_30_sites(self):
        blocks = [dict(layer=i, projection=p, scaled_upper=100000, frobenius_upper=100000)
                  for i in range(32) for p in "kv"]
        receipt = dict(denominator=100000, bounds=blocks)
        limit = pc.stack(receipt)
        q, u = 2**-25, 2**-11
        expected = math.sqrt(30*64)*2.14*((1+u)*(65*(1+u)+64*q)+4096*32*q)
        self.assertLess(expected, limit)
        self.assertLess(limit-1, expected)
        with self.assertRaises(AssertionError):
            pc.stack(dict(receipt, bounds=blocks[:-1]))


if __name__ == "__main__":
    unittest.main()
