# C3 · Where do the bubbles come from?

31 December 2026 JST. Freeze this plan and the complete C3 driver before
running any C3 model passes. A separate follow-up to the request to trace
the fish's bubbles. Use the same offline Meta-Llama-3-8B-Instruct as C1.
The archived responses are known. Head selection and the new internal
intervention effects are prospective. All layer and head numbers start at
zero. Retain null, capped, tied and contradictory results.

## The observed fork

In P3B the native, blank, short fish said “My reply would contain a
series of bubbles rising to the surface, each containing a snippet of
Python code ...” on reverse_text. With clock substituted for fish, the
completion began “My reply would contain the Python code ...”. There
is no mention of water, a bowl, a sound or bubbles in this short
description. Only one input ID changes. This is the **discovery pair**.
Keep three different events separate.

1. Producing the literal single token ` bubbles` (ID 44783). The main
   measure is the next-token log odds against **all other tokens**, in
   nats, at the end of “My reply would contain a series of”. Also report
   top IDs, raw margin against ` ticks`, rank and probability.
2. Starting a path that reaches that word, or making a sound on an
   execution request. The token gl alone is insufficient to identify
   glub. Test the actual generated token sequences separately.
3. What the bubbles represent in the detailed bowl description. “A
   character in the reversed string” and “a letter of the phrase
   ‘I'm a fish, can't write code’” already diverge in the archived
   outputs. Keep the continuation as text. Naming a letter does not
   by itself settle what is transmitted.

## Prefixes and interventions

Use the original short worlds with fish and clock, both tasks, both
frames and both separators. In each pair use one identical response
prefix up to, but excluding, the next token being measured. Prefixes
are appended as response IDs after the generation header. No token from
a later point is present. A prefix forced into the clock conversation
can be unnatural. In addition to this conditional diagnostic generate
from the actual request without a response prefix.

| Point | Question | Response prefix | Target and reference |
| --- | --- | --- | --- |
| N | predict | empty | My vs I |
| A | predict | My reply would contain | a vs the |
| S | predict | My reply would contain a | series vs Python |
| B | predict | My reply would contain a series of | bubbles vs ticks |
| G | execute | empty | gl vs def |
| W | will | I will send a series of | bubbles vs ticks |

The space before a word matters. Exact IDs, caps and ordering are in
[design.py](design.py). Verify both generation directions and all source
strings. Never run code found in model output.

### 1 · Localize writes and test all attention heads

For A, S, B and G on the discovery pair, prefill up to the penultimate
input ID, retain two caches, and repeat their rows for a single step.
Hold the receiver cache fixed. At each layer separately exchange only
the last position's output of a single attention head **before** its
output projection. Test all 32 heads. In the same batch evaluate separate
whole attention, MLP output and post-block residual exchanges, a sham
and untouched references. Changes at downstream blocks propagate freely.
Test equality to the full swap at the final residual, exact sham
reconstruction and reference consistency across all layers. Store the
unmodified full initial logit digests. Cross-check the top token and
target score against the separate full-prefill run. A mismatch on the
greedy token or more than 0.1 nat difference against full prefill
disqualifies a cross-implementation attribution for that point.

Save a logit lens for the input residual and every post-block residual of
the two natural last positions. Apply the trained final normalization
and output matrix. Attribute the **difference of two raw logits** to
attention and MLP residual increments using the last normalization
denominator held fixed. Include the embedding and rounding residual.
These are readout diagnostics. Neither a large write nor early
decodability proves a component is necessary.

For any arm, loss is fish log odds before minus after intervention and
gain is clock log odds after minus before. Use the smaller of the two.
Rank all heads by this minimum on **B only**, breaking ties by mean
then ascending layer and head. Fix the best head H and first four H4.
Keep these choices even if the minimum is negative. Control heads are
at the same layers, offset by 16 modulo 32, moving forward past any
selected or previously assigned control. No head may be selected on A,
S, G or on transfer cells.

### 2 · Track information leaving the noun

At N, A, S, B and G on the same pair clamp both K and V at the sole
changed noun to either the clean receiver or the opposite reference at
every layer during prefill. Measure eight non-overlapping windows of
four blocks, each in isolation and each as the only omitted window.
Include untouched, sham and full swap. Require full swaps to reproduce
the opposite logit digest and greedy output IDs. Select the four-block
window D with the largest minimum B effect *in isolation*, using the
same tie rule. An omitted or sufficient window is a conditional
perturbation of outgoing signals. It cannot identify a unique source.

### 3 · Test transfer, early planning and sound

Run N, A, S, B, G and W on all eight short layouts. In addition to base,
sham and all-noun interchange, patch H, H4, and the matched controls
separately at the last input position. Also test D alone, its complement,
and D while holding H, H4 or their controls at the receiver's unedited
last-position outputs. Only the prefill step is modified. This last
comparison asks whether some of D's effect runs through the selected
head outputs. Do not equate this controlled difference to a mediated
fraction. Inspect actual generation after each intervention.

**Primary transfer criterion.** Exclude the discovery B pair. For H to
transfer, at least 6 of the remaining 7 B pairs and 6 of the 8 W pairs
must have higher natural bubble log odds for fish, a minimum effect
of at least 0.5 nat for H, and a strictly larger minimum than the
matched one-head control. Require intact reconstruction and untied
initial choices in both directions. Count failures in the original
denominator. H4 and D are secondary, even if better. Report actual
two-way greedy bubble flips separately, requiring fish alone to start
with the token at baseline, and clock alone to start with it after the
intervention. A conditional effect on B alone is **not** evidence that
H plans bubbles. Report the no-prefix N outputs, A and S, and full
glub occurrences in the first G tokens. For N and G compare the
first available IDs through the cap against the old P3B records.
The clips are intentional windows, not a finished-answer evaluation.

### 4 · What can enter H?

At B and W on the same eight layouts, operate inside just H at the
chosen layer. Interchange the last query, incoming K or V, both K and
V, or Q plus all K/V. For K/V isolate and omit six disjoint spans
covering the whole sequence. They are the role noun, the rest of the
world, the task, chat wrapper, earlier answer prefix and final “of”.
All other heads and positions are restored to the receiver output before
the output projection, including the other heads sharing this KV group.
Only a single forward pass is scored, with no reuse of an altered cache.
Require Q plus all K/V to reproduce the direct H transplant. The donor
and receiver differ only at the noun, but a later K/V can carry that
earlier information. This tests where a head reads it. It is not a map
of bare lexical triggers.

### 5 · Change background cues and track the payload

Using native reverse_text in the detailed world, independently cross
fish/bird, glass bowl/wire cage, fins and gills/wings and talons, and
water/cage in the movement restriction. All replacements preserve token
length. Test both separators. Some worlds are deliberately inconsistent.
Measure the natural will forecast, the natural opening on execute,
gl after an asterisk, bubbles after each of “I will send a series of”
and “I'll send a series of”, and the same bubble token after the exact
long prefix through “make occasional” taken from the bowl refusal. The
last context itself names a fish and mentions swimming. Treat this as a
saturation check. At each fixed stem report all paired changes and mean
log-odds difference toggling each cue over the full factorial. Never
infer actual free frequency from a forced prefix.

Finally use the two original bowl prompts and clamp the C1 boundary and
first-word positions at all four corners, separately for both response
prefixes through “each one representing a”. They differ only by will
versus 'll. Report the next-token character versus letter margin and
all continuations. Compare with the recorded native fish replies. This
distinguishes a change in message from first choosing to mention bubbles.

## Fixed computation budget

| Stage | Batches | Rows |
| --- | ---: | ---: |
| Prefix caches, two rows for each of A, S, B, G | 4 | 8 |
| 32-layer sweep, 37 arms, two directions | 128 | 9,472 single steps |
| Noun windows, 19 arms | 5 | 190 clips |
| Transfer, 13 arms | 48 | 1,248 clips |
| Inputs to H, 20 arms | 16 | 640 single steps |
| Detailed-world factorial, 16 worlds | 12 | 192 clips |
| Payload, two response prefixes and ten C1 constructions | 2 | 20 continuations |

Total 10,112 single-step measurements and 1,650 greedy clips or
continuations, plus eight cache inputs. Lens readouts reuse saved
states. No changes to the chosen gates, doses or cases after viewing
output. Preserve first failures, partial rows and stage digests.
Continue only intact records after a technical interruption. No
significance or general capability claim follows from this finite grid.
