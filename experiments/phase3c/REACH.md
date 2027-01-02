# Can this displacement reach the other reference on its own axis?

**An exploratory prediction made during C2.** I examined replies and
geometry for 12 layouts, through PQ/0/1/native, and the relative error
of the tail length reconstruction on the next layout. The predictions
below concern the remaining four PQ/1 layouts. They are still being
collected. Their answers, alignments and distances have not been used
to set these predictions. Their wording, names and formulas are shared
with the first four PQ layouts. No new generation or editing is planned.
The [original gate](TRANSFER.md) is unchanged.

## Why make another comparison?

For the free noun, the full D intervention crosses the
[paired distribution criteria](DISTRIBUTIONS.md) on all eight XY
layouts and none of the first four PQ layouts. The PQ contrasts have
higher cosine with D but also a larger displacement along D. Alignment
alone ignores the units in which the operation moves the pair.

Let X and Y be the unedited fish and clock K/V windows and D the
archived mean difference. Use all sites and both projections. In units
of one D, the separation is

    r = ((X − Y) · D) / ||D||².

On this coordinate alone, ignoring rounding, each edit of size a
reaches the other original reference at a = r. The relative ordering
of the two edited recipients changes at a = r/2 because they move
in opposite directions. These statements have different meanings.
They say nothing about the orthogonal components of X and Y.

The first twelve observed separations are about 0.45–0.59 for XY
and 1.38–1.57 for PQ. Keep the existing doses 0.5, 1 and 2. For each
of the last four PQ layouts predict the following, and report misses
without changing these comparisons.

1. The separation is strictly between 1 and 2. The measured norm of
   either single-dose edit is too small to reach the original opposite
   reference on D even if perfectly aligned. The half-dose edits
   together cannot reverse the relative order on D.
2. The double-dose edits together reverse the relative order on D.
   Require a lower bound on the realized projection, allowing FP16
   rounding. An unresolved interval counts as unconfirmed.
3. For the free noun, the full-dose distribution moves closer to
   the opposite reference on each side but does not reverse the
   pairing (S ≤ 1e-10). The double dose reverses it and also moves
   both sides closer. Inspect exact generated nouns separately. No
   prediction of reciprocal binding follows from these criteria.

## What was recorded

Retain uncertainty about the actual post-edit dot products. The
runner recorded pre-edit dot products and the norms of the realized
edits, not their directions. Use Cauchy–Schwarz as an upper bound
on projection. For a lower bound use that rounding to a nearest FP16
number is at least as accurate as returning the original FP16 number.
Allow for FP32 arithmetic before rounding and in the recorded reductions.
Document the arithmetic model, check it on known examples, and leave
uncertain cases undecided. Require the interval statement across
all 17 questions, counting the layout once. Test on all 16 layouts
and mark the final four separately.

An upper bound that precludes reaching the donor on D cannot preclude
a change of answer. Conversely a reversal of this ordering cannot
certify a particular response. D may be partly a lexical or mention
signal. Comparing the two alphabets does not separate wording, tags,
norm, or relative sensitivity.
