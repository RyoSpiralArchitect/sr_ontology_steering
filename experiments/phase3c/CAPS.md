# How far can rounding move the two clamped prefixes?

This explanatory check came after the [reach plan](REACH.md). The
original [distance bounds](BOUNDS.md) and their four predicted cases
stay unchanged. Here we add a condition on the numerical model of
the attention projections. It makes the bounds on the **edited**
coordinate tighter. No prefix, query, activation or model answer
is regenerated.

## What changes in the argument

As before, M denotes a signed movement toward D at dose a, and d
denotes the length of D. If the unedited stack of 64 projections at
30 positions has norm at most R, the distance between realized and
intended movement satisfies

    ‖M − aD‖ ≤ L
    L = ((1 + u32)(1 + u16) − 1) (R + a d_high) + 1,403 q

where u32 = 2⁻²⁴, u16 = 2⁻¹¹ and q = 2⁻²⁵. This bounds the FP32
addition and the FP16 rounding, including absolute error q per
component for subnormal half precision. The sign of the addition
does not matter. Expanding the square gives a lower bound using the
measured displacement length m with its original uncertainty.

    (M · D)/d² ≥ a/2 + (m_low² − L²)/(2 a d²)

Use the less favorable endpoint for d, and intersect with the
original bounds. Require both recipients and all 17 records of a
layout to pass a stated threshold. Check separately for going beyond
the midpoint, going beyond the donor's original coordinate, and
reversing the relative ordering. A projection past the donor does
not imply closeness in the other dimensions.

## Bounding R from the local checkpoint

The capture reads the four already pinned weight files, with no
forward pass. It uses only the input RMS normalization scales and
the two bias-free K/V matrices at each layer. Values are read as
BF16 and converted to FP16 as in the runner. The receipt contains
upper bounds and digests, no model parameters.

Use the 4,096-dimensional input to a projection. Assume that before
multiplication by the learned scale, the normalized vector t satisfies
‖t‖ ≤ 65. In exact arithmetic RMS normalization with a nonnegative
epsilon gives at most 64. The slack allows a large margin for FP32
normalization and the conversion to FP16. For instance, for finite
FP16 inputs, ordinary FP32 sums of squares give a relative error below
0.00025. With a relative error of at most 0.001 in reciprocal square
root, one FP32 multiplication and FP16 rounding this is still below
65. The proof only needs the bound 65.

Let W be the projection and g the learned scale. Absolute value
is entrywise. Set B = |W| diag(|g|). Let C bound the Euclidean
operator norm of B and F the Frobenius norm of W. Write s for
the rounded scale product with t. Then

    ‖ |W| |s| ‖ ≤ (1 + u16) 65 C + 64 q F.

The last term follows from the norm 64 of the all-ones vector.
For each B use a strictly positive 1,024-vector z and compute

    C² ≥ max_i (B Bᵀ z)_i / z_i.

In fact the maximum itself is an upper bound on the largest
eigenvalue of B Bᵀ. The similar matrix diag(z)⁻¹ B Bᵀ diag(z)
is nonnegative and its largest row sum equals that maximum. Apply
it to an eigenvector at a coordinate of largest absolute magnitude.
The associated eigenvalue cannot exceed the largest row sum in
magnitude. Four iterations choose z, with a positive floor. No
eigenvector convergence or exact optimization is needed.

The two final nonnegative matrix-vector products, ratio and square
root use FP64. Products of the two FP16 parameters are exactly
representable there. Under the ordinary reduction model fewer than
6,000 rounding factors occur along a path in that ratio calculation.
Even the 4,194,304-square Frobenius sum has a relative factor below
10⁻⁹. Inflate the computed norms by a relative 10⁻⁶ and round up
to a multiple of 10⁻⁵. The small receipt can be verified against its
manifest without weights. Repeating the norm extraction itself requires
the checkpoint.

## An envelope for summing the products

We allow ordinary FP32 accumulation with a final FP16 rounding. We
also give a looser envelope that covers a binary reduction tree of
nearest FP16 additions, with products rounded or fused into an addition.
The constants matter because the nearest-point argument alone can
leave the edited order uncertain.

Write u = u16, p = 11/12. For a finite FP16 sum of two representable
numbers of magnitudes A and B, its magnitude is bounded by

    min((1 + u)(A + B), A + 2B, 2A + B)
    ≤ (Aᵖ + Bᵖ)^(1/p).

The relative bound holds also for a subnormal sum of two FP16 values,
which is exact. The other two bounds hold because either original
operand is itself a possible rounding choice. To prove the last
inequality, take A ≥ B and x = B/A, treating A = 0 separately.

- If x ≤ 1/2047, concavity gives (1 + 2x)ᵖ ≤ 1 + 2p x ≤ 1 + xᵖ
  since (2p)¹² < 2047.
- Above 1/2047 the ratio (1 + xᵖ)^(1/p)/(1 + x) is nondecreasing
  up to 1. Its log derivative has the sign of x^(p−1) − 1. At
  1/2047 the first case already gives a ratio at least 1 + u.

Use T = (1 + u)|product| + q at a leaf. This covers a rounded
product. For an exact product fused with a representable accumulator
of magnitude A the magnitude is at most (1 + u)A + T and at most
A + 2T. Together these imply all three bounds with B = T. If two
exact products are rounded once after summing, their two T bounds
already suffice.

By induction over the binary tree, the result is at most the sum of
the Tᵖ terms raised to 1/p. Concavity bounds this by 4096^(1/11)
times the sum of T, a factor below 2.14. For FP32 accumulation the
products of two halves are exact in FP32, and even a serial FP32 sum
has a coefficient below 1.001 before its final conversion. The same
2.14 envelope covers it.

Thus the norm of the 1,024 outputs at this position is at most

    K = 2.14 ((1 + u) ((1 + u) 65 C + 64 q F) + 4096 q × 32).

Sum 30 K² over the 64 projections and round the square root upward.
The receipt for this checkpoint gives **R = 86,719**. These last
operations and the comparisons against the gap use rational arithmetic.

## Scope of the guarantee

These are conditional inequalities. In addition to [the original
assumptions](BOUNDS.md), require the stated normalization bound,
the bias-free projections with the captured weights, and one of the
above arithmetic models, with finite results and gradual underflow.
The archive does not instrument the low-level matrix multiplication
kernel or certify every possible mixed-precision tree. Retain the
original weaker intervals alongside the tighter ones. No equality
between this projection and the model's decision rule is assumed.
