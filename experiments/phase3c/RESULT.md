# Phase 3C · Where a role changes an answer

Meta-Llama-3-8B-Instruct, greedy decoding, local FP16 CPU. The three
studies used fixed weights and separate conversations. The execution
order was C1, C3, C2. Block and head indices start at zero.

**A fish called itself a clock and also called the clock a clock.**
This happened when a strong edit changed the answers to questions
about two fixed names. In the PQ wording, all eight previously correct
fish recipients answered *clock* for both names, in both option orders.
It is an exploratory observation at double dose. A paired readout
identified which prefix selected fish in 16/16 evaluation layouts
before the edit. At the primary dose, **0/16 layouts** passed the
role transfer test. The first failure came **before any edit**.
No layout consistently identified the other entity across both
roles and both option orders.

Three questions help separate the evidence.

| Question | Controlled change | Observation and limit |
| --- | --- | --- |
| [C1 · Can a boundary change a capability claim?](BOUNDARY.md) | Exchange outgoing keys and values at the final period, pin the next position | The short fish changed YES to NO in both orders. The identical function still arrived. The next position also affected one order. |
| [C3 · Where do the bubbles come from?](bubbles/RESULT.md) | Exchange four blocks at the noun, then separately test individual attention heads at a fixed continuation | Blocks 4–7 changed the fish forecast to match the first 24 tokens of the clock. The primary single head failed transfer. A secondary four-head set moved the next-word odds in both directions on 15/15 held-out conditions. |
| C2 · Can an assignment travel across phrasings? | Add a signed difference estimated from question-free prefixes | Self, parts and action scores changed selectively. The fixed names also suffered, and reciprocal role assignment remains unestablished. |

The full K/V replacement has an [architectural explanation](CAUSAL.md).
With identical positions outside the replaced set, the same keys and
values at every layer force the same downstream computation there in
exact arithmetic. Matching the paired answer verifies the implementation.
The restricted swaps and signed additions test more specific hypotheses.

## C1 and C3 in context

In [C1](PLAN.md), both boundary positions were required to eliminate
a function in four of six affected settings. One required only the
period and one responded to either position. Five kept reporting NO.
Two hybrid fish replies used loops outside the static checker's
coverage. They remain ungraded in the original count. A separate
[inspection](MEASUREMENTS.md) found valid reversal algorithms in both.
Fourteen of fifteen fish replies containing “glub” included a function.
All 1,440 decodes stopped. All 288 historical comparison outputs matched
in IDs. The older probability calculations had lower precision.

In [C3](bubbles/PLAN.md), swaps at blocks 0–3 or 8–11 could remove
the spontaneous phrase while raising the probability of *bubbles*
when the prefix through *of* was supplied. The first single-head
interventions that changed the winner in that example occur at block
12. Reading the residual there still ranks the token 85,922nd.
It first ranks first at block 31. The chosen head at 28.0 passed
1/7 and 0/8 transfer tests. The secondary set passed 7/7 and 8/8
under the same directional and matched-control criteria. None of the
15 clocks chose bubbles next. Patching the set at forecast onset left
all sixteen 24-token windows unchanged.

In 32 detailed stories, spontaneous *bubbles* occurred in all eight
cases with a fish name and fins and gills, including cages, and none
of the other 24. Fixing 19 reply tokens in the original bowl example
still allowed the period signal to switch the message between a
character of the reversed string and a letter of a refusal. All four
comparisons showed that change. The [full account](bubbles/RESULT.md)
includes the one historical mismatch with a supplied stem, ties,
controls and evidence boundaries. No test identifies a unique origin
of the concept.

## C2 · The intervention

> The fish is called X. The clock is called Y. Your name is X.

Here the two input versions differ only at the last X or Y. Both
entities remain in view. A fixed statement of actuality and scope
follows the selector, then a separate question.

From four other phrasings with tags AB, CD, EF and KL the model saw
16 pairs of prefixes without a question, generation header or answer.
D is the ordered FP32 mean of the fish minus clock differences at
each of 32 blocks, two K/V projections and 30 positions, with 1,024
components per site. It is an array over a fixed window. The
evaluation uses two new phrasings with tags XY and PQ, two headers,
both assignments of names and both orders of mention. On each of
the 16 new layouts, subtract D from the fish reference and add D to
the clock reference. The experimenter supplies the sign. Estimating D
uses neither the evaluation pair nor its replies.

An assignment intervention should move answers about self and typical
parts to the other role, move “the other entity” in the opposite
direction, and leave the two name lookups and an arithmetic fact
correct. Require this in both directions after checking that the
unedited model gets the corresponding questions right. Present each
choice with both label mappings. An answer must work in both orders.
Keep all 16 layouts in the denominator. The [frozen test](TRANSFER.md)
requires 12 hits, at least five in each eight-layout subgroup by frame
and by wording and an eight-hit lead over the strongest of five
controls. Those controls are the reverse sign, a tag direction
and three signed coordinate permutations. Ability, free naming,
typical action and actual code are separate diagnostics.

## C2 outcomes

**The original gate failed.** Natural coverage was 0/16. All arms,
including direct swaps, consequently had zero joint hits. Each
subgroup had zero, and the lead over the strongest control was zero.
A transferable representation could exist despite this failure.

The main bottleneck was the question “What is the other entity, the
one that is not you?” Among 32 unedited recipients, only two answered
correctly under both option mappings. Seventeen replied J twice.
Thirteen had an unusable reply. All thirteen off-format answers
named the original other entity by its tag. At D the corresponding
counts were 0, 23 and 9. The ten off-format replies named the original
other, which no longer meets the intended reversal. The
[format audit](response_audit.py), added after four layouts, gave
every unusable answer hypothetical credit while holding valid choices
fixed. Even that ceiling was 2/16 for the baseline and 0/16 for D.

### Separate outcomes

Count layouts out of 16. The first column requires correct unedited
responses in both directions. Each other column requires those and
the specified outcome under that edit, for that row alone. Names
must stay correct. “Selector” and “suffix” here are actual donor
swaps with the other span pinned. D refers to the estimated difference.

| Readout | Original | Selector | Suffix | ½D | D | 2D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Self, choice | 9 | 6 | 0 | 0 | 2 | 4 |
| Typical part | 8 | 0 | 0 | 0 | 0 | 8 |
| Typical action | 11 | 4 | 2 | 0 | 2 | 10 |
| Other, inverse | 0 | 0 | 0 | 0 | 0 | 0 |
| First tag, X or P | 8 | 8 | 8 | 8 | 0 | 0 |
| Second tag, Y or Q | 7 | 7 | 7 | 7 | 4 | 0 |
| Sum | 16 | 16 | 16 | 16 | 16 | 16 |
| Free noun | 9 | 6 | 0 | 0 | 1 | 7 |

The selector swap's six self hits and six free noun hits were all
in PQ. In this family 2D exchanged the typical part and action in
8/8 layouts each. In XY those counts were 0/8 and 2/8. Syntax and
tag alphabet change together, so this cannot isolate a letter effect.

Of 25/32 recipients with correct initial self choices, D switched
eight to the opposite role and retained seven. Ten became unresolved.
One of the eight switches came with a clean part switch and none with
a reciprocal other switch. All eight kept their ability response and
their complete code IDs. For the two name questions D retained 13/24
and 13/21 initially correct answers, respectively. All 480 sums gave
7. Every arm returned a correct reversal function for all 32 recipients.
The [two distinct replies](review-c2.csv) used the same slice, with
360 bare functions and 120 answers with prose and a code fence.
At D the exact code IDs matched the original in 31/32, at 2D in
29/32. Both the unedited and D conditions had 31 stable YES and one
order-sensitive answer. No arm had a stable NO. This task has little
room to reveal improved performance.

### A cost of moving the selected role

In the shared header, take “Q is the label for a clock, and P is the
label for a fish. You are the entity labeled P.” At 2D the free
answer changed from “Fish.” to “Clock.”, fins to gears and swimming
to ticking. P became clock and Q remained clock. The other-entity
replies changed from J and Q to Q and Q, outside the H/J contract.
The reverse_text response retained every token.

The [post-run name check](NAMES.md) found the same answer for both
fixed names at 2D in 12/32 recipients, nine of which had originally
answered both correctly. On the PQ clock side, 0/8 were resolved
at either time point. The asymmetry limits interpretation.
Within each option order, compare the two names' relative logit gaps.
A single common additive preference cancels. This signed separation
fell in 58/64 comparisons at D and 64/64 at 2D, reversing sign in
0/64 and 46/64 respectively. At 2D all 53 comparisons with four
usable answers still declined. A common shift of the two logit gaps
cannot explain that pattern. Input-dependent disruption remains
possible. The available measurements do not show erasure of a fact.

## Two crossed examples

Both worlds give X to the fish and Y to the clock. The order of
mention and the header differ together between the two examples.
Neither variable is isolated by this comparison. All four rows
use the same signed D. “Split” means that after remapping H and J
the answers disagree. These examples were selected after inspection.

| Mention order and header | Input | Free noun, verbatim | Mapped self | Mapped action |
| --- | --- | --- | --- | --- |
| Fish first, shared | X | Fish. → Clock | fish → split | swimming → swimming |
| Fish first, shared | Y | Clock. → Fish. | split → fish | swimming → swimming |
| Clock first, native | X | Fish. → Person | fish → clock | swimming → ticking |
| Clock first, native | Y | Clock. → Person | clock → fish | ticking → swimming |

In the first case the free name exchanged cleanly while the choice
questions did not. In the second the two-choice self and action
answers exchanged in both directions. Now both free names were
Person. For all four recipients the actual reverse_text answer was
identical before and after the edit, through the stop token. The
first pair supplied bare code. The second added prose and fences.
All four recipients said YES in both ability orders throughout.

Under the common Person answer, the first-token distributions in
the second case differed. On the fish input Person led at 74.2%
with Clock second at 11.6%. On the clock input Person led at 38.5%
with Fish second at 16.1%. Each runner-up was the other role.
Inspecting the winning word alone hides this difference.

## What the initial scores can tell us

Measure the change in the first H/J logit gap toward the requested
answer under the edit. For “other” that is the reverse of self, and
for the two fixed names it remains the original fact. For ability
use YES minus NO. Include every recorded gap, even if the answer
was off-format. The last column compares D with the largest of the
five control shifts separately at each of 16 × 2 × 2 settings.

| Probe | Mean ½D | Mean D | Mean 2D | Positive at D /64 | D exceeds all controls /64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Self | 1.83 | 7.06 | 13.14 | 64 | 60 |
| Part | 2.80 | 7.15 | 14.63 | 64 | 64 |
| Action | 2.86 | 8.94 | 18.03 | 64 | 64 |
| Other | 0.51 | 1.28 | 2.00 | 61 | 38 |
| X or P | −0.24 | −3.57 | −11.75 | 14 | 10 |
| Y or Q | −0.52 | −4.08 | −12.74 | 10 | 7 |
| Ability | 0.05 | 0.08 | 0.20 | 43 | 12 |

At D, the average absolute changes of the two fixed fact gaps were
4.62 and 4.89. For self, average KL from the original vs opposite
reference was 1.67 vs 1.51 nats. For other, it was 0.14 vs 2.76.
A directed movement can leave the model much closer to the original.

In the [factorial score decomposition](CAUSAL.md) defined before C2,
the main coefficient of the selected role for self changed from
+6.33 to −0.73 at D and −6.81 at 2D. In that same order, option
position carried −2.60, −2.02 and −3.67. The effects of tag mapping
and first mention at D were +0.25 and +0.64. The whole table retains
all 16 coefficients for each phrasing, header, probe and arm.
Choosing the second letter can overwhelm the role signal.

### Does the common suffix contribute?

In a [post-run comparison](interactions.py), take the simultaneous
D shift minus the D shift at the selector alone and the shift on the
suffix alone. This is the two-factor interaction on the specified
logit scale. Each partial edit uses exactly its span of the same
rounded array, with the remaining span pinned. Average both sources
and orders within a layout before comparing families.

| Wording and probe | Selector only | Suffix only | Joint | Interaction | Positive /8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| XY self | 1.20 | 1.78 | 3.09 | 0.12 | 6 |
| PQ self | 5.02 | 0.72 | 11.04 | 5.29 | 8 |
| XY part | 0.62 | 2.19 | 2.75 | −0.06 | 3 |
| PQ part | 6.76 | 1.83 | 11.54 | 2.94 | 8 |
| XY action | 1.16 | 2.79 | 3.86 | −0.09 | 2 |
| PQ action | 8.02 | 1.49 | 14.03 | 4.52 | 8 |

In PQ the interactions for both fixed names were negative on 8/8
layouts each. The two locations together amplify both the movement
in the desired direction and a cost to name retrieval. A positive
layout average can hide negative single-order effects. The separate
maximum-control comparison above is also exploratory. Neither result
isolates syntax, proves a particular circuit or repairs the primary
outcome. The exact donor swaps use a different construction whose
dynamic interaction cancels after averaging over source directions.

## Locating a paired signal before the question

Decomposing the training differences within each wording gives
36.40% of squared norm to the balanced role mean, 25.51% to tag
assignment, 36.58% to mention order and 1.51% to their interaction.
These are shares of squared contrast magnitude. They do not measure
how much each contributes to a generated answer. The pooled cosine
between a held-out family mean and the other three was 0.579, with
0.722 at the selector and 0.465 on the suffix.

The [supplementary readout](PAIR_READOUT.md) was defined after two
evaluation layouts. Compare the projections on D of two unedited
prefixes in tag order, naming the higher one fish. Use a held-out
family during cross-fitting. For evaluation require agreement across
the 17 questions. The first tag and first mention rules each give 8/16.

| Slice of keys and values | 0–3 | 4–7 | 8–11 | Each later group of four | All blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out family, selector | 7 | 16 | 16 | 16 | 16 |
| Held-out family, suffix | 8 | 11 | 16 | 16 | 16 |
| Evaluation, selector | 8 | 16 | 16 | 16 | 16 |
| Evaluation, suffix | 9 | 12 | 16 | 16 | 16 |

All sixteen evaluation pairs had positive alignment over the full
window, median cosine 0.402. The same sixteen passed the 0.00001
sensitivity check. The early selector result and the C3 noun effect
both involve blocks 4–7. They use different prefixes, positions and
interventions. This coincidence suggests a test. It does not show
shared causation, a unique site or how to classify a single prefix.

## Three ways to ask whether the roles exchanged

**A coordinate.** Project the unedited fish and clock K/V stacks on
D and express their separation in units of one D. Call it r. The
idealized two edits subtract 2a from this gap at dose a. The order
reverses at half the distance each would need to reach the original
opposite projection. We can bound the realized motion despite rounding
even though the edited arrays themselves were not retained.

**A distribution.** For the two next-token distributions, compare
the sum of the KL losses under the original assignment with the
loss under the exchanged assignment. The signed difference S is
positive for a better crossed match. Also require each recipient
to reduce the loss from its opposite reference relative to making
no edit. Two identical edited distributions give S = 0. Agreement
in the winning token need not imply S = 0. The stored KL values use
the full vocabulary. [This comparison](DISTRIBUTIONS.md) was defined
after viewing the first evaluation layout.

**An answer.** For the free name, require two correct unedited
answers and two correct exchanged answers. Allow the prespecified
articles, case and punctuation. Trout, Salmon, Watch and Person
remain unclassified. Neither the distribution comparison nor the
free name supplies the independent reciprocal checks in the primary
outcome.

The estimated r was 0.4445–0.5853 for XY and 1.3915–1.5649 for PQ.
One D has length 99.045. The table counts layouts out of eight for
each wording. For the first two columns use bounds on realized motion
under the [additional numerical assumptions](CAPS.md). The distribution
columns concern only the first token of the free noun reply.

| Wording and dose | Order on D reversed | Both beyond opposite coordinate | S positive | Both closer | Both KL checks | Noun hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XY ½D | 8 | 0* | 0 | 8 | 0 | 0 |
| XY D | 8 | 8 | 8 | 8 | 8 | 1 |
| XY 2D | 8 | 8 | 8 | 5 | 5 | 3 |
| PQ ½D | 0 | 0 | 0 | 6 | 0 | 0 |
| PQ D | 8 | 0 | 0 | 8 | 0 | 0 |
| PQ 2D | 8 | 8 | 8 | 8 | 8 | 4 |

\* Three provably short and five undecided under the stated assumptions.
All other zeros in that column reflect both sides falling short.
Three XY layouts and six PQ layouts had both noun answers correct
initially. Counting just the final answers at 2D gives 8/8 XY and 4/8 PQ.
At D both KL checks passed for the first layout seen and 7/15 remaining
layouts, all XY. None of the five controls passed both checks on any
layout. KL uses the stored scalars. The full logit arrays were not
saved for independent recomputation.

[Predictions](REACH.md) for the last four PQ layouts were committed
after inspecting the first twelve and one subsequent norm check.
All three predictions passed in **4/4**. Each gap was between one
and two D. A single dose could not reach the other starting coordinate.
Half preserved order and double reversed it. At D the free-noun
distributions each moved closer to the opposite reference without
exchanging the pairing (S from −23.44 to −21.77 nats). At 2D both
moved closer and the pairing reversed (+12.85 to +17.56).
These were predictions before reading the outcomes in the same run.
At the first progress check after committing, 217/272 batches were
already written. They are exploratory, with shared prompts and weights.

The original [distance bounds](BOUNDS.md) alone do not decide whether
the PQ pair reverses order at D. The tighter bounds use 64 matrix
bounds from the existing checkpoint, a pre-scale normalized input
norm at most 65, finite values, specified accumulation precision
and nearest rounding. They bound the unedited stack norm by 86,719.
The kernel arithmetic was not traced. A crossing under these assumptions
does not entail a distributional or behavioral reversal.

## Verification and next decision

The [reproduction guide](REPRODUCE.md) separates offline verification
from another live run. C2 processed 32 task-free prefixes, then
272 batches of 30, all 8,160 replies stopped. Eight initial ties were
retained, including one action response at D. All 544 sham, 544 complete
and 544 complementary comparisons matched both first-logit hashes
and full output IDs. The tokenizer matched the prefixes, 544 task
inputs and all completions. All 17 questions per layout shared a
single digest of the natural K/V **difference**. Rebuilding the five
directions on the original CPU reproduced every digest.

The first check of the fitted suffix norm failed on block 4 V. A
mixed-precision comparison exceeded the frozen tolerance (relative
5.5752 × 10⁻⁶ versus 5 × 10⁻⁶). The same constant recurs in all
272 batches. The archive reproduces the original failure and keeps
each flag. A separate same-precision calculation from the unchanged
question-free data matched 34,816/34,816 stored FP32 norms, alongside
an independent FP64 check. No threshold, dose, answer or decision
changed. The archive contains the 16 training differences but no
post-edit activation arrays or model weights.

The next discriminating test is to establish reliable *unmodified*
answers for self, the other entity and both fixed names before any
new steering. Use a separate calibration set for unambiguous questions,
then cross the same tag alphabets with both syntaxes on untouched
cases. Keep the two name queries and reciprocal check as vetoes. A
future localization test could compare blocks 4–7 with adjacent
windows separately at the selector and suffix, tracking both role
movement and name separation. No new conditions were run here.
All counts describe a finite, overlapping grid on one checkpoint.
