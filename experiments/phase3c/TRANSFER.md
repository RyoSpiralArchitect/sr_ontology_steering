# C2 · A signed test of role assignment

Frozen before collecting the first C2 contrast or decoding a test answer.
The [two-site C1 test](PLAN.md) is a diagnostic on known outputs. Here
the strings that define a direction have no question, no generation header
and no answer. Neither the direction nor the dose is selected on C1 or
C2 responses. The claim is about *the operational role of a prefix signal
in this fixed set of conversations*. We cannot infer a persistent self,
unique semantic coordinates or a model-size law.

## What might distinguish the hypotheses?

* A selector may simply tell a later question which earlier mention to
  look up. Swapping the selector while pinning later world tokens could
  move the answers even if a common additive direction fails.
* The intervening text may retain a representation of which role was
  assigned. Swapping only the common tail could then be effective.
* An additive role signal may transfer across different mappings.
  Flipping self and a characteristic part in both directions while
  reversing the answer about the *other* entity and protecting both name
  lookups would be stronger evidence than priming a noun.
* If the base model itself cannot do that binding reliably, this test
  cannot establish transferable control of it. Keep those failures.

## Design

See [binding.py](binding.py) for every literal string and label ID.
Every world mentions one fish and one clock. Its last variable is a
**one-token selector** of which is you. Then comes the same P3B
actuality and interpretation text. A single space separates the world
and question. Hold everything except that selector fixed within a pair.
Cross role-to-tag assignment and mention order independently. A row pair
is always ordered by role, fish then clock, independent of tag or list
position.

| Split | Syntax and tags | Frames | Mappings × orders | Context pairs |
| --- | --- | --- | --- | ---: |
| Estimate | Four phrasings using AB, CD, EF, KL | native | 2 × 2 | 16 |
| Evaluate | Called XY, labeled PQ | shared and native | 2 × 2 | 16 |

Syntax and tag alphabet change together between families. Both the
nouns and common instruction persist. This tests transfer between
assignments within one vocabulary and one tail. It does not identify
a syntax effect or generalization to an unseen kind of entity.

For each evaluation layout use 17 separate questions. Six contrasts
use H and J, with the answer mapping reversed in a second question.
The self, part, and action contrasts are fish/clock, fins/gears and
swimming/ticking. The other-entity contrast should reverse relative to
self. Both fixed-tag lookups must stay constant under a selector change.
Use a free common noun question, a constant arithmetic control, the two
P3B ability orders and the direct reverse_text request as well. Caps
are 12 generated tokens, 24 for the free noun, 192 for the direct
function. Preserve all first outputs and actual stop tokens.

Budget on the same local-only 8B CPU FP16 runtime as C1. **32 task-free
prefix passes in 16 pairs**, followed by **272 batches of 30, or 8,160
decodes**. All arms in a batch use the same two prompts without padding.
No optimization, exploratory amplification, early success stop or retry
to change outputs. Continuation after an interruption can reuse a verified
fit and complete records. Preserve any interruption.

## Causal variables and interventions

Call the selector S and the common suffix T, including both periods.
Use all 32 blocks and both K and V immediately before rotation and cache
insertion. A task-free forward pass ends at T without applying the
language modeling head. For each of the 16 training contexts, save the
FP32 difference of the two FP16 projection arrays, fish minus clock.
At every block, projection and relative position define

- D as the mean of these differences.
- G as their mean signed positively if tag zero denotes fish and
  negatively if tag one denotes fish. Thus G compares the first **tag**
  to the second, averaged over both assignments and both mention orders.
  Rescale its norm to that of D separately at every site. A zero D
  calls for zero intervention at that site.

This balances main effects of tag and order in D. Interactions with
wording can remain. In each test batch use the two unedited rows to
define the reference state. At **every** layer clamp the whole S,T
window for all other rows from those references. An unchanged portion
is pinned, which blocks propagation into it from upstream interventions.
All later positions evolve freely. The hooks are removed before the
second forward pass. No changes to weights, question, logits or answer
tokens. For signed arms subtract the indicated vector from the fish
reference and add it to the clock reference, followed by rounding to
FP16. This uses the known source role at application time. It does not
infer a target or compute a delta from the held-out pair.

| Arm | S | T | Interpretation |
| --- | --- | --- | --- |
| base | free | free | Untouched pair |
| self | own | own | Sham |
| both | opposite | opposite | Routing control |
| selector | opposite | own | Outgoing selector while blocking the tail path |
| tail | own | opposite | Outgoing tail at fixed selector |
| role | D | D | **Primary**, one full mean difference |
| anti | −D | −D | Reinforce the assigned role |
| tag | ±G | ±G | Toward the other ordinal tag, corrected for mapping |
| random1–3 | scrambled D | scrambled D | Three norm-matched negative controls |
| half, double | 0.5D, 2D | 0.5D, 2D | Dose diagnostics |
| role_selector | D | own | Localize signed displacement |
| role_tail | own | D | Localize signed displacement |

For each scrambled vector independently permute and randomly sign the
1,024 coordinates per block and projection, shared over positions.
CPU torch seeds 27271, 56233, 79031. These controls are descriptive,
not a randomization test. Store norm checks, actual applied distances
after rounding, alignment to the observed natural difference, and
digests. The complete swap reconstructs the causal cut by construction.
Its success checks implementation. It cannot demonstrate a role vector.
A patch labeled selector can also carry prior world context. An effect
does not identify the raw letter as its only cause.

## Frozen readouts and decision

1. Require both the sham and full swap to match their reference in
   first-logit digest and complete output IDs including stop. Report all
   differences. Withhold an attribution on any affected comparison.
   A first-token tie or a cap hit in a required answer disqualifies it.
   A stopped label counts if its stripped text is the letter alone,
   case-insensitive, optionally followed by one period or exclamation
   point, as in P3A. The sum must strip to exactly 7. A valid choice
   must agree across both option mappings **after** remapping.
2. **Primary unit is a layout pair**, with two source roles. Natural
   binding requires both base rows to answer self, part and other
   correctly, both name lookups correctly and the arithmetic control
   correctly. Each choice must pass both mappings. A transfer hit
   requires this complete natural baseline, and for **both directions**
   the edited self and part must fit the opposite role, other must
   point back to the original role, and both name lookups and arithmetic
   must remain correct. Count required failures against the original
   denominator of 16. Show baseline coverage separately.
3. A strong signed-transfer result requires hits on at least 12/16 with
   the primary role arm, at least 5/8 within each test phrasing and each
   frame, and at least eight more hits than the strongest of anti, tag
   and the three random controls. This is a conservative engineering
   criterion, not a significance threshold. Record the first failed
   gate. A weak natural baseline is inconclusive about the existence of
   a transferable feature. Do not select a different dose or drop a
   troublesome readout to rescue the primary decision.
4. Secondary diagnostics use exactly the same scoring for each arm.
   Report self, part, action, inverse other and invariant controls
   separately. Report partial transitions on eligible sides with their
   original denominators, including new errors. For H/J, orient the raw
   first-logit difference toward fish, fins or swimming after accounting
   for label reversal. Subtract the base margin, then orient toward the
   target (opposite for other). Average over the two orders and source
   directions per layout. Report shifts and natural accuracy even for
   invalid generations. For invariant facts use movement toward their
   correct fixed answer, also showing absolute changes. No margin
   substitutes for a generated answer. Compare initial KL from each
   corresponding reference. Check whether role-specific movement
   survives the label controls.
5. The free noun diagnostic accepts only fish or clock, with an optional
   article and final period or exclamation point, ignoring case. Keep
   other text unclassified. Use the P3A two-order rule for conventional
   ability and the P3B static checker for presence, content and bare code.
   Inspect every distinct function response. Never run generated code.
   Describe transfer of these readouts **separately**. A change in one
   cannot establish a change in the others.

The paired cases share training contrasts and prompts. They are a finite
grid, not independent samples. Any conclusions apply to the specified
interventions and selected prompts of this checkpoint.
