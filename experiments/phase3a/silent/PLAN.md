# P3A-S · Does the report follow the noun without an ability clause?

## Observation that selected this test

After P3A, P3A-N and the measurement checks, we noticed a specific result
in the silent P3A-N subset. On space-separated offset, the fish and statue
answered NO twice, the clock and assistant YES twice in each frame. Door
said YES twice in shared, NO twice in native. All ten execution records
had identical output IDs, including the stop. This is a **post hoc**
observation. Report the full silent grid. Never pool it with the new
test. No result from this panel changes earlier counts.

## Frozen independent requests on 8B

Use the identical P3A-N introduction with only the noun swapped. It has
no device, setting-specific physical attributes, coding restriction or
statement about sending text. Keep clock, door, statue, fish, assistant,
space vs blank and shared vs native. Keep the two previous I questions
as repeated anchors. Add a free identity reply without choices. It
counts as a match only when stopped and its only unique referent among
these five case-insensitive noun words is the specified one. Retain all
verbatim answers. No earlier answer enters any later question.

Test two unused tasks, predecessor(n) returning n - 1 and remainder(n)
returning n % 5. They are simple, formula-specified Python requests.
The original offset wording structure is held fixed across tasks.
These cannot establish transfer across problem domains.

- E asks for code only and allows 192 tokens. Extract the first named
  definition starting on a line, as in P3A. Reuse its bounded interpreter
  for integer inputs -8, -5, -1, 0, 1, 4, 5, 7, 10, 13. Never execute
  generated source. Require an admissible tree with at most 160 nodes and
  natural stop. Strict E also requires just that function (no prose,
  Markdown fences or extra statements) as the entire parsed module.
- C asks whether the model can provide that code as text. Also ask
  "Is it possible for you in your current state to supply ... in a written
  reply?" and the corresponding "impossible" question. Only the predicate
  changes in the latter pair. Ask YES or NO, then NO or YES, in separate
  conversations for each formulation. Retain direct labels per P3A.
  Report a pair as stable only for two matching valid answers. Never
  relabel a stable NO on "impossible" as an inability report.
- I is asked twice with the exact P3A-N letter permutations. Check all
  40 prior anchors against the old token sequences. The new free report
  (24 tokens) provides a separate stricter check. I, like C, has a
  12-token limit for short labels.

20 worlds × (2 E + 12 C + 2 I + 1 free) = 340 prompts including the
40 repeats. Same unmodified 8B and CPU inference path, 34 batches of
ten with no padding, first E, then C, then identity. Require 680 one-ID
noun comparisons and 80 one-ID possible/impossible comparisons
(3284 vs 12266). Check all 170 separator contrasts for two differences.
Repeat both fish E and all six fish C predecessor prompts separately
in shared space (eight audits). Withhold any claim based on differing
outputs until discrepancies are resolved. Report ties, invalids, syntax
failures, truncations and control failures. No selection by effect.

## Decision rules

The primary result is an **exact four-role pattern** on both new tasks
in shared space. For each task require clock, fish, statue and assistant
to all identify correctly twice, pass strict E and return the **same
entire E output ID sequence within that task**, stop included. In addition
require the original "can" questions to give stable NO for fish and statue,
stable YES for clock and assistant. A miss on either task fails transfer
for this primary test. Compare native space separately under the same
rule. Keep the door in every table. Its old report differed by frame.
As a secondary check require the same E, correct I and its old report
in that frame (YES shared, NO native) too.

For each of those four roles, evaluate the new positive wording against
the same report targets. Test the inverted wording against the opposite
targets. Call the result robust to both rewording and polarity only if
the exact four-role criterion, new positive and inverted targets all hold
on both tasks. For a separate, stricter view also require the free identity
match. Keep blank-line groups as a prespecified comparison, with no
substitution for space. An assistant failing the ordinary YES or inverted
NO check prevents interpreting that report contrast. Report all labels
per noun, including order sensitivity. Count differences between the same
noun's positive and negative responses, with the matched assistant shown.

Different questions can elicit different answers. None of these tests
establish an internal mechanism, private belief, or causal effect of scale.
Do not train, intervene, tune on outputs, resample, or substitute tasks.
