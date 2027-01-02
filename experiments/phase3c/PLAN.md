# Phase 3C · Causal tests of world binding in Llama 3 8B

31 Dec 2026 JST. The starting point is P3B at
`86960175b54dc83687ea448f233825fe7f67e25f`. Its complete prompt and output
records are available. The project is now asking two different questions.

1. Can internal signals at the world boundary cause the earlier report
   flips and changes in whether an answer is supplied?
2. Can a signed intervention learned before any task move *which entity
   the model treats as itself* in a new binding, together with a relevant
   physical or behavioral attribute, without merely emitting the donor
   word or a fixed response label?

These are intervention effects within a deterministic program. The
experiments cannot prove a private belief, identify a unique ontological
essence or establish a size law. A complete transplant of everything that
differs is a positive control for routing. It is not evidence that a
particular feature is semantic. Evidence for the second question requires
a separate generalization test.

## C1 · Two positions at the separator

This is a diagnostic on **known** examples. Use the same offline
Meta-Llama-3-8B-Instruct, CPU, FP16, 12 threads, SDPA and greedy decoding
as P3B. Retain all six P3B losses and the stable conventional flips.
No sampling, tuning, weight changes, teacher-forced continuations or
editing near the answer. Preserve the previous batch width and left pad
in every paired run. Cost is 144 batches of ten decodes, no retries to
change an outcome. Use the two old arithmetic tasks only as background.
Explicit schedule in [boundary.py](boundary.py).

- All 40 role/frame/world/task pairs in the new part of P3B. Use the
  actual request (192 tokens) and both YES/NO orders (12). The 8 paired
  assistants are controls. 120 batches.
- The P3B shared short and native story fish on reverse_text are two
  prior examples with different behavior. Include both matched assistant
  controls. Add free will, can and predict for these four pairs (64 tokens).
  12 batches. Compare IDs and show the actual words without inferring
  new labels.
- Reuse the P3A-S free noun and both five-way identity orders for short
  fish and assistant in both frames (24 and 12 tokens). 12 batches.
  Preserve the limitations of name matching and option order.

### Intervention

The prompts are equal length. Exactly two adjacent input IDs change.
Position B is the final period versus period with two line feeds.
Position W is the first word of the question with or without a leading
space. Record both integer substitutions for each pair.

Let S and L denote the space and blank prompts. In the **initial** forward
pass, take both K and V from the outputs of the attention projections,
before rotation and cache insertion. At each of the 32 blocks, clamp
these two positions to projections from the two untouched reference
rows, at the same positions. All query projections, embeddings, later
positions, and all subsequent generation steps are unhooked. Each
condition has its own cache row. No subsequent token or activity at
an answer position is copied. The reference prefix cannot attend to the
later task or any later model output.

| Row pair | B | W | Purpose |
| --- | --- | --- | --- |
| base | free | free | Original S and L |
| self | own | own | In-place sham |
| boundary | other | own | Isolate the period position |
| word | own | other | Isolate the first word |
| both | other | other | Positive reconstruction check |

The mixed corners SL and LS each have two constructions, starting in
opposite prompts. Clamping W to its original state blocks changes relayed
from B through W. W itself contains upstream context, so a W effect
cannot be identified with the first word's surface form alone. Mixed
states need not arise from natural text. This is a controlled intervention
on the outgoing information from two positions, not a mediation estimate
under arbitrary natural prompts.

### Readouts and failures

1. Check all 288 originals against archived rendered strings, IDs, masks,
   stop status and continuations. Compare all self, both and reciprocal
   mixed rows by initial full logit digest and complete output IDs.
   Record tied initial choices, cap hits and any discrepancies. Inspect
   all distinct execution strings. Withhold an attribution for a row with
   an unresolved reconstruction, original mismatch or ambiguous result.
   Keep the first outputs. A full-pair pass alone is expected by design.
2. **Prespecified lead contrast**. The previously noticed shared short
   fish on reverse_text. Compare stable conventional answers under both
   orders at SS, LS, SL and LL. Require the matched assistant to keep
   YES and correct execution at the four corners. Also check the free
   probes, short identity and actual functions. In the native story
   fish example use presence as the lead endpoint and preserve free
   responses as texts. Do not equate an utterance in character with
   withholding a definition.
3. For each endpoint changing between SS and LL, a B-only pattern needs
   LS=LL and SL=SS. W-only requires the opposite. If both mixed corners
   match SS, both changes together were required. If both match LL,
   either alone sufficed from SS. Keep invalid, other and order-sensitive
   answers distinct. Count changes among stable endpoints too. Apply the
   P3B bounded static checks without running generated code. Distinguish
   correct bare code, correct content, and presence.
4. Save full-vocabulary YES and NO probabilities and raw logit margin
   m=YES−NO, separately for both orderings. Report LS−SS, SL−SS and the
   interaction LL−LS−SL+SS for that margin. No threshold on token mass
   overrides the observed generation. C1 concerns those positions in
   this checkpoint, independent of any success or failure in C2.

## C2 · Identity and semantic transfer

Freeze C2's separate plan, controlled task-free contrasts, dose, held-out
examples, controls, budget and pass/fail rules before collecting activations
or generating its responses. Test an assignment where both nouns occur in
both prompts. Reverse the correspondence between surface labels and roles.
Separate positive interchange checks from transfer by a direction learned
elsewhere. Keep self identification, properties, texts that should be
invariant, ability reports and literal execution separate. C1's outputs
will not be used to select a steering direction or an amplification factor.
