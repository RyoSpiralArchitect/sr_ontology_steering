# D3 secondary · Which blocks identify a role, and which change the answer?

Fixed after MN calibration, before reading D2 or running D3.
No new model calls, no changes to the main gate. Use the same
[paired readout](../phase3c/PAIR_READOUT.md) and the existing 40 arms.
Count discrimination in unmodified states separately from causal effects.

## Repeating C2 on the extra crosses

Use the pre-question S, T and combined K/V differences recorded in
each D3 batch. Each observation is an input pair in a fixed layout.
Dot with the original C2 role tensor for the same slice. Convert the
score difference back into alphabetic tag order **before** predicting.
Use each of the 8 four-block windows and the whole depth, both K and
V and each individually. Keep the 16 familiar layouts and 16 new
crosses separate. Require the predicted tag to be consistent on all
19 requests, report ties as undecided and preserve the 0.00001
cosine sensitivity count. Neither an isolated prefix nor an internal
state of self is classified. This experiment supplies a pair and
asks which prefix specifies fish.

The main location of interest is 4–7 at S. Compare with 0–3 and
8–11 and report every block group. If this signal travels to T
later, discrimination there may emerge later. For the 16 familiar
layouts, compare the exact input delta hashes with those in C2.
Floating point evaluations may vary across widths. No truncation,
refit or selection by the new outputs is permitted.

## Asking what the signal can do

For kind and name requests, separately for self and other, average
the target-directed initial log probability gap over both versions
and both recipients within a layout. Use the same definition as in
[the intervention protocol](INTERVENTIONS.md). Calculate each gap
even when the generated answer is invalid, then average the 32
layouts equally. Include eligible counts and actual swaps from the
main evaluation next to these changes. Name and kind scores have
different scales. Do not rank the two tasks by gap magnitude.

For window starting at b, compare two settings.

- **Alone.** The gap change for band b against base.
- **Given the later blocks.** The gap change for exchanging b
  through 31 minus the change for b+4 through 31. Use both as the
  full change, band28 as from28, and base for from32.

The eight conditional differences telescope exactly to the change
under full exchange. The isolated differences need not. A common
nonlinearity, compensation and order dependence are possible.
Show both in original log units, including negative values. Divide
the *average* changes by the average full change only when it is
positive. Ratios can exceed one. Neither is a mediation fraction.
Keep fixed-fact scores and original answers visible in separate
tables. Check the complementary symmetry in the recorded arm pairs.

For 4–7 alone also contrast allowing the common tail to respond with
pinning it, and compare the isolated K and V exchanges with both.
Report the residual after summing K and V. These compare interventions
on specific outgoing edges. They do not determine the unique site
where a concept is formed or a population effect.
