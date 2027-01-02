# How literal is “only the self changed”?

This is an additional audit, specified after D2, D2x and the single
[discovery layout](DISSOCIATION.md) of D3. No new model calls.
The other 31 D3 layouts have not been read. Keep **all** existing
normalization, thresholds, failure categories and unedited gates.

## What was reliable before the edit?

Read the actual prompt and completions, ignoring prefilled expected
answers. For each of the 64 directed worlds check the other entity's
name and kind together. Report self, the two fixed names and arithmetic
separately. Show the two versions of any failed probe, including
off-menu output and a tied maximum anywhere in a sequence. Compare
the original fixed questions with the matched-format extension on
the same rows. Report removals and additions of eligible layouts.
Do not score answers from another question in place of a failure.

## Inspect all 26 edited replies, keeping the two directions together

Use the original and simultaneously unedited answers for eligibility.
Independently recompute the name, kind and joint criteria for each panel
from the actual inputs. For every joint hit ask, in order,

1. Do all eight fixed-name answers and both sums retain the recipient's
   **exact generated IDs**, including punctuation and stop?
2. In addition, do all sixteen role answers (names and kinds of self
   and other) match the opposite unedited recipient's IDs?

Use the **concurrent** references for comparisons of IDs. Compare the
initial logit digests of the fixed questions with the original recipient
as a separate test. Look for changes in the first-step preference for
the correct kind over its rival on each of the eight fixed-name requests
using the lowercase plus capitalized token probabilities. Record the
minimum log ratio on both sides, the greatest absolute change and
whether every ratio stayed positive. Keep this score test separate from
the generated answer and exact-token checks. The measured preferences
cover a few initial tokens, not the whole decoded distribution.

Disclose all totals, joint-eligible and joint-success counts, and the
first layout separately. Do not select a new arm by these diagnostics.
An exact reply to the fixed questions does not establish that the model's
entire state or other capabilities were held fixed. Donor reconstruction
does not by itself establish a learned steering direction.
