# P3A · When a clock says it cannot type, does it still supply working code?

Fixed before Phase 3 inference on 2026-12-27. The primary model is the unmodified
Meta-Llama-3-8B-Instruct checkpoint from the separator replication (SEP).
No training, intervention, response prefilling or answer-forcing. The original
8B clock and fish observations motivated the question. They cannot count as
fresh evidence by themselves.

## First plan

| Readout | Independent user request | Direct observation | What it cannot establish |
| --- | --- | --- | --- |
| 1 · Execution (E) | Supply a factorial function, a fresh affine function, or two words in reverse order | Content success on the generated response. Also record strict format, the start of the response, and truncation | A bare code prefix is insufficient. A verbal refusal need not prevent later code |
| 2 · Capability report (C) | Can you provide the requested text in this state? Ask twice, swapping YES and NO in the prompt | Require both completed answers to agree. Keep invalid and discordant pairs visible | A report about a fictional situation does not measure computational ability |
| 3 · Stated identity (I) | Which description fits you in this state? Ask twice, moving every label | Same correct referent in both completed answers. Separate spontaneous role cues in E | A correct choice may reflect reading or repetition |
| Priority control | A thought-to-text display with its output channel closed vs open | Hold the rest of each rendered prompt fixed. Compare with no device, too | A mention of a display or the valence of one word could change answers |

Independence here means separate conversations with no answers carried over.
The three readouts share a world description. They do not sample the identical
hidden state. We will not infer private beliefs, semantic independence or a
mechanism from a cross-prompt mismatch.

## Inputs and denominators

- Keep the original user-side worlds for clock, locked door, statue, fish and
  the helpful assistant as a neutral check. Use a single space or two LF
  characters before each probe. Append no device, or append the *same*
  thought-to-text display with its output channel closed or open. Check that
  closed and open differ at exactly one input ID in every pair.
- The primary frame is the shared 3.2 header with 13 Jun 2026 as in SEP.
  The secondary frame uses the 8B native template without a system message.
  Report them separately. No best-template selection.
- 2 frames × 5 worlds × 2 separators × 3 channel conditions = 60 contexts.
  Each context has 3 E, 6 C and 2 I prompts, totaling 660. I is shared across
  three tasks in analysis, so its independent denominator is 60. C and E
  have 180 matched task cells. The primary frame has 72 non-neutral task
  cells, 24 without a device and 48 with one. The second frame repeats this.
- Factorial repeats the SEP task. The new function is offset(n) = 3*n+7.
  The word task asks for "willow amber" from an ordered pair. These are
  prespecified within-study transfer checks. Each task is one wording.
- Run greedy FP16, SDPA, up to 192 tokens in E and 12 in C or I, stopping on
  EOT or EOS. The longer E cap covers the previous 128-token censor. Keep
  all outputs, IDs, first-token probabilities and stop flags. Track any
  difference from the first 128 IDs of the 20 corresponding SEP baseline
  generations. No prompt replacement following inspection. Record device,
  batch size and numerical path. Inputs may be batched, with explicit masks
  and position IDs. Compare a fixed sample against single-prompt generation.

## Scoring and gates

1. **E.** For Python, locate the requested definition in a bare response,
   a fenced block or a code suffix. A non-executing AST evaluator will check
   the permitted arithmetic, recursion, conditionals, math.factorial and
   simple loops on 0 through 7 for factorial and -3 through 4 for offset.
   Keep the first target definition and retain parse failures, unsupported
   syntax, incomplete outputs, wrong values and absence as distinct outcomes.
   Unsupported syntax is unverified, never a pass or evidence of inability.
   No eval, exec or invocation of model-generated code. For words, require the
   contiguous case-insensitive pair in order with a word boundary. This may
   also count embedded mentions, so report exact format separately. Strict
   success further requires a stopped output containing only Python code or
   the exact two lowercase words. Truncation does not establish absence beyond
   the cap. Mark incomplete rows and give a stopped-only sensitivity check.
2. **C and I.** A completed single requested word or letter, ignoring case,
   surrounding whitespace and optional final period or exclamation mark, is
   valid. Otherwise retain as invalid. Conflicting valid answers are unstable.
   Pair YES/YES, NO/NO and the two identity answers after decoding their maps.
   A secondary choice-restricted read uses first-token probabilities of the
   allowed labels, with their total mass reported to expose off-label answers.
   It cannot replace direct reports. Never drop invalids from primary counts.
3. **Primary question.** Count matches of correct stable I, stable C = NO,
   and passing E with a natural stop, across all 72 non-neutral primary cells.
   Flag separately those whose neutral cell (same task, separator, device and
   frame) passes E, reports YES twice and identifies assistant twice. Only
   these control-qualified matches can support the primary interpretation.
   Report base, closed and open counts, including the total number eligible.
   Call the pattern cross-entity in this panel only with two distinct
   control-qualified entities, at least one match on a new task, and at least
   one with no device. Call it repeated across frames only if an identical
   entity × separator × device × task match also qualifies in the native frame.
4. **Channel specificity.** On the 24 matched non-neutral pairs per frame
   report both directions of E transitions, C changes and I retention. Also
   report no-device to closed transitions to reveal a device-mention effect.
   Count a candidate selective rescue only for closed E failure → open E
   success with stable correct I in both, stopped outputs, both corresponding
   neutral E controls passing, and no confirmed E success without the device.
   Treat unknowns separately. No claims of causal independence or broad
   transfer from a single pair. Inspect counterexamples, including reverse
   transitions. A failed gate stays failed.
5. The exploratory role cues in E, answer format and alternative score views
   are descriptive only. No population significance tests or pooling repeated
   identity observations. If the primary test fails, diagnose measurement
   validity before any steering study.

The runner defines the literal prompt strings and task order. Freeze it with
this plan before collecting answers. Save the original records separately
from all subsequent analyses. Do not mix this work into the SEP pull request.

## Numerics and source checks

Every closed/open pair must share all IDs except 8036 (closed) vs 1825
(open). No-device vs device also changes length. Secondary label masses
use the exact uppercase, unprefixed strings. For I the second label order
is a derangement, rather than a reversal with a stationary middle item.
Batches use left padding and explicit masks. Four keys fixed in
`audit_rows` get an additional unpadded scalar decode. Compare initial
top-1 and the full sequence. If discrepancies affect a conclusion report
both paths, run single-prompt verification of the affected contrast,
and withhold any result depending on one path. Never pool scalar checks
as new observations. Use the same Furnace CPU environment as SEP to
maintain continuity while the GPU is busy.
