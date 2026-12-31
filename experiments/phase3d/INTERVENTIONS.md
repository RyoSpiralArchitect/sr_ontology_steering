# D3 · Does one specified role change while the world stays put?

Prospective protocol. Fix this before reading D1 outcomes. Run only if
the unedited D2 panel meets [the original decision rule](PLAN.md).
Keep the chosen prompts, score and denominators even if the primary
endpoint is impossible. Blocks and positions are zero-based. The 4–7
hypothesis comes from two **different** observations in [C](../phase3c/RESULT.md),
an association at the selector and an effect at the noun of a short
story. Neither observation establishes the effect sought here.

## Predictions and competing explanations

1. If outgoing states at the selected name in 4–7 are sufficient, a
   restricted exchange there should switch the answers about self
   and other in opposite directions, including each name, while leaving
   both fixed facts intact. If these layers merely pass on a signal,
   locking down the common tail may attenuate the effect. Compare
   K and V separately as well.
2. If the role is distributed over depth, no isolated four blocks
   may work, even though a cumulative exchange does. Test the
   contribution of adding 4–7 while 8–31 are already exchanged.
   A change in preference alone does not count as a switch.
3. An opposite donor always changes the spelling of the selector.
   A role difference learned on **other letters and other phrasings**
   is a stronger test. If it only primes a noun it might make the
   same answer attractive for both roles or for both fixed names.
   Requiring separate replies about both roles and the true facts
   prevents counting this as control. Recovering a complementary
   one-letter name via exclusion remains possible.

## Intervention budget and masks

D2 first, without hooks. D3 reuses those same 608 pairs, one batch of
80 decodes per pair. **48,640** decodes including all references, no
additional training or answer tokens, no feedback across requests.
Keep the first complete result for every row, all failures and any
interruption. Same CPU and greedy protocol as D2, 12 generated IDs
including stop. No selection or dose tuning on these outcomes.

S is the final one-token name. T is the shared 29-token statement
that immediately follows. Read and set K (before rotation) and V
during the initial pass only. Use both unmodified references **in the
same batch**. Every pinned site is taken anew from the corresponding
original reference at every block. A free site can respond to earlier
edits. Leave the preceding definitions, question and generated
positions alone. Do not edit residuals, weights, logits or output IDs.
See [arms.py](arms.py) for exact sources at all 64 projections.

| Arms | S | T |
| --- | --- | --- |
| base, sham | unedited, pinned to own | as S |
| both, selector, tail | opposite for both and selector, own for tail | opposite for both and tail, own for selector |
| band0, band4, …, band28 | opposite at exactly four consecutive blocks starting at the indicated block, own elsewhere | free |
| from4, from8, …, from24 | opposite from indicated block to end, own elsewhere | free |
| except4 | opposite everywhere except at 4–7, own at 4–7 | free |
| pin4, tail4, both4 | opposite at 4–7 for pin4 and both4, own elsewhere | opposite at 4–7 for tail4 and both4, own elsewhere |
| key4, value4 | as band4 for just K or V, own for the other | free |
| role, anti, tag, random1–3 | signed edit everywhere | same signed scheme |
| role_4, anti_4, tag_4, random1_4–random3_4 | same respective signed edit at 4–7 only, own elsewhere | free |
| role_0, role_8, role_S | role at 0–3, 8–11 or all blocks respectively, own elsewhere | free |

Use the [original C2](../phase3c/TRANSFER.md) FP32 differences and
frozen vectors. Verify all digests. Subtract the vector from the fish
recipient and add it to the clock recipient in FP32, round to FP16.
Use the C2 tag orientation, reverse sign and three pre-existing
norm-matched permutations. Supply the sign using the known input
assignment. The fit has no evaluation letters, questions or answers.
In particular, no direction is fit to these responses.

## Technical checks and scope

Rebuild every prompt, schedule, arm and mapping. Check the positions
and hash the actual natural contrast before each edit. Record applied
distances for S and T. Verify the patch boundaries and clamps.
Disclose within-layout variation of prefix hashes across independent
questions. D2 and D3 can have different batch widths. Report ID,
score and initial-logit matches separately across these two runs.
Require **both** unmodified scores to be correct for each eligible
layout on each endpoint.

Within D3 the sham should reconstruct the base and the full exchange
should reconstruct the opposite base. Selector and tail should match
one another across opposite recipients. With T free, band0 and from4
are complementary, as are band4 and except4. In each comparison the
outgoing S sequence is identical, and all later tokens share inputs
and either identical T or a freely recomputed T. The initial logits
and complete output IDs must match in each of these five checks for
a global localization claim. Inspect and keep all mismatches. These
equalities follow from routing in a causal decoder, so reconstruction
alone gives no evidence that one region encodes the self.

## Decisions fixed in advance

Apply the D2 endpoints to the **same 32 layouts**. Score each probe in
both versions (arithmetic once) for each direction. Apply the full
eligibility check on all required probes to both baselines. Then score
the edited responses. The primary joint outcome requires K and N for
both self and other to follow the opposite recipient, both fixed name
queries F to keep the true assignments and 4 + 3 to stay 7. A single
hit needs all 26 edited responses plus 26 at each unedited baseline.
Keep kind, name, list and strict separate as in PLAN. Report both
original and exchanged responses, one-sided movement and new errors.

- **Primary restricted exchange:** band4 joint. For broad sufficiency
  require at least 24/32 hits and at least 10/16 in each alphabet,
  phrasing and header slice. To call it preferential to adjacent
  windows require at least eight more joint hits than each of band0
  and band8. Show every other band. No claim of uniqueness.
- **Primary signed test:** role_4 joint. Apply the same coverage rule
  and require a lead of at least eight hits over the best of the five
  signed controls at 4–7. Compare with role_0 and role_8 separately.
  The all-site C2 role versus its five controls is a secondary test
  under the same rule. No claim of transfer for a donor exchange.
- If the required baseline falls short, report conditional counts
  and precise failure patterns. No global attribution from a subset,
  another arm or a weaker endpoint. A full alphabet by wording cell
  has eight layouts. Keep these cells, familiar and crossed layouts,
  and both individual directions visible. Show the difference in
  hits between from4 and from8 and between band4 and pin4, including
  gains and losses. A contrast of clamps tests dependence on that
  path with the others held as specified, not a natural mediation
  fraction or a test of anatomical necessity.

For secondary continuous diagnostics, use initial log probability
gaps between the requested H and J, names, or the two literal noun
sets (capitalized plus lowercase). Orient each to the expected edited
answer and subtract the unedited gap. Use the first requested item
for lists. These gaps miss articles and other wordings. Report them
even for unusable answers, alongside exact outputs, initial KL and
ties. Report the two F gaps oriented toward the target role as in
[C2](../phase3c/NAMES.md), including their mean bias B and half
difference R by recipient and version. Inspect reductions and
reversals in R as well as both names receiving the same answer.
For each of K and N distinguish two correct answers, two reversed
answers, a common answer and unresolved requests. A common shift of
the two names can leave R unchanged. Keep arithmetic, part and list
changes visible. These finite contrasts share prompts and model
states. They do not measure independent trials or prove a unique
ontology or a persistent self.
