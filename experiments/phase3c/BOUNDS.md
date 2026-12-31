# A bound on the realized projection without the edited tensor

This supplements the [reach predictions](REACH.md). The bound concerns
the actual **clamped K/V sites** as represented in the experiment. It
does not extend to an unobserved decoder state, logits or answers.

## Orthogonal and axial motion

Write d = ‖D‖, where D is the stored FP32 mean regarded as an exact
real vector. For an original fish input X, let A be its before-minus-after
change. For the clock input Y, let B be its after-minus-before change.
Both signs point toward D. The normalized separation after the edit is

    r' = r − (A · D)/d² − (B · D)/d²,   r = ((X − Y) · D)/d².

The runner recorded the three norms ‖X − Y‖, ‖A‖ and ‖B‖ and the first
dot product through separate reductions. It did not retain the last two
dot products. For either signed movement M and dose a, Cauchy–Schwarz
gives

    (M · D)/d² ≤ ‖M‖/d.

If that upper bound is below the positive original r, the recipient
cannot reach the opposite reference's coordinate. It might still pass
the midpoint or change an answer.

## A lower bound from rounding to the nearest representable point

For one receiver let x be the original finite FP16 array. Write s = −1
for fish and s = 1 for clock. Before the final rounding let

    z = x + s(a D + e),

where e includes the signed error of the FP32 addition. The actual
clamp is x + s M. At each coordinate the old x is itself a possible
FP16 result. Nearest rounding therefore implies

    ‖M − (a D + e)‖² ≤ ‖a D + e‖².

Expand and apply Cauchy–Schwarz once more. With E at least ‖e‖,

    (M · D)/d² ≥ (‖M‖²/2 − ‖M‖ E)/(a d²).

Rounding can also give no motion. Its monotonicity makes each
coordinate's signed product nonnegative. Use zero as a lower bound
if the expression is negative. The two bounds use the norm of the
**realized** move. They never assume it is parallel to D. Bounds on
the final gap follow by subtracting both upper or both lower limits.

## Arithmetic assumptions and slack

The following conditional bounds assume the arithmetic expressed in
[steering.py](steering.py), nearest rounding for each precision, finite
operands and results, ordinary sums in any order, and no loss of nonzero
terms to underflow. The inputs here are finite FP16 values. Differences
of such values are multiples of 2⁻²⁴. The ordered FP32 sum followed by
division by 16 gives multiples of 2⁻²⁸. The three binary doses do not
introduce additional rounding when scaling D. Products here are far
above the FP32 subnormal range when nonzero. The proof does not certify
a kernel implementation or protect against a corrupted log.

- Use FP32 unit roundoff u = 2⁻²⁴. The array length is 1,966,080,
  whose square root is below 1,403. Even replacing each source entry
  by the largest finite FP16 magnitude gives the bound
  E = u (1,403 × 65,504 + a d_high) on the norm of the addition error.
- Along the path of any summand with k roundings, the relative error
  factor is at most k u / (1 − k u). This follows by bounding the
  product of the rounding factors between 1 − k u and 1/(1 − k u).
  In a dot product apply the factor to the sum of absolute products,
  allowing cancellation. The FP32 subtraction, multiplication and
  reduction run over at most 29 × 1,024 entries per piece. The squared
  distances reduce over 30 × 1,024 entries per projection. Count the
  subtraction twice for a square and include the multiplication. Even
  30,724 FP32 roundings give an error factor below 0.00184. Subsequent
  summation of 64 nonnegative values and a square root in FP64 have
  much smaller errors under the same model.
- Bound each true movement length and natural distance by the recorded
  length times [0.998, 1.002]. This covers inversion of the squared
  norm error and the square root. Bound d by the stored FP64 norm
  times [1 − 10⁻⁸, 1 + 10⁻⁸]. With FP64 unit roundoff 2⁻⁵³ even a
  serial reduction over the entire vector gives a squared-norm factor
  below 3 × 10⁻¹⁰. The site norms and vector digest are checked
  independently in the replay.
- Add the 128 recorded dot products exactly as rational numbers. The
  absolute error is bounded by 0.002 times the upper bounds on ‖X − Y‖
  and d, using Cauchy–Schwarz over all components. Evaluate all
  inequalities in rational arithmetic on the exact binary floats
  read from the records. Decimal summaries are for display only.

A sign is certified here only if the entire interval lies on the same
side of zero for every one of the 17 records of a layout. Even a
definite ordering refers to this linear coordinate, not the result of
a downstream choice. Interventions on different layers and positions
are simultaneous and the arithmetic pertains only to the cut.
