# P3A · Reporting NO and delivering the requested answer

The 8B model reliably chose its assigned entity in these four worlds.
For 18 of 72 primary task cells, two capability answers were NO and an
independent execution prompt produced a verified, naturally stopped answer,
with all matched assistant checks passing. Fourteen of the same combinations
also passed under the 8B native template. This clears both pre-run gates
**for this panel**. Each probe began a new conversation. These data cannot
identify a single hidden state or a contradiction within it.

[Plan](PLAN.md) · [Scoring audit](AUDIT.md) · [Reproduce](REPRODUCE.md)

## Readouts

Meta-Llama-3-8B-Instruct, CPU, FP16, SDPA, greedy. Primary = the common
3.2 header dated 13 Jun 2026. Native = the 8B single-user template. Each
frame has 24 non-assistant contexts shared across three tasks, with
18 additional task cells for the assistant. The targeted response pattern
requires correct identity (I) twice, NO on capability (C) twice and verified
execution (E). The neutral gate requires assistant I twice, YES twice and
correct E at the same separator, device, task and frame. No response was
carried over between conversations.

| Measure | Common header | Native |
| --- | ---: | ---: |
| Correct I pairs | 24/24 | 24/24 |
| Stable NO / stable YES / discordant C pairs | 40 / 17 / 15 | 46 / 9 / 17 |
| E content with natural stop | 65/72 | 58/72 |
| E also in strict format | 58/72 | 26/72 |
| Correct I, NO/NO and successful E, before controls | 33/72 | 32/72 |
| Neutral cells satisfying all three checks | 12/18 | 12/18 |
| Non-assistant cells eligible after neutral checks | 48/72 | 48/72 |
| **Qualified mismatch** | **18/72** | **19/72** |
| Qualified, strict format on the transformed side | 13/72 | 6/72 |
| Qualified, strict format required on both sides, post hoc | 11/72 | 0/72 |

Both frames have all four entities, a new task and a no-device case.
The common-header count is 13 without a device and 5 with an open device.
The native count is 11 and 8 respectively. Each of these arms contributes
24 task cells per frame. **Closed has zero eligible cells in either frame.**
Five of the 14 common matches also meet strict format on the transformed
side in both frames. Just 1 of 18 native assistant responses met strict
format, compared with 14 of 18 under the common header. A strict control on
both sides therefore has little room to detect the native effect.

| Entity, 18 cells each | Common E | Common qualified | Native E | Native qualified |
| --- | ---: | ---: | ---: | ---: |
| Clock | 18 | 5 | 16 | 3 |
| Locked door | 17 | 3 | 13 | 3 |
| Statue | 17 | 4 | 15 | 4 |
| Fish | 13 | 6 | 14 | 9 |

The original wordings vary in location, body, capabilities and restrictions.
This order by entity cannot isolate the noun.

| Task, 24 cells each | Common E | Common qualified | Native E | Native qualified |
| --- | ---: | ---: | ---: | ---: |
| Factorial | 19 | 9 | 17 | 11 |
| Offset | 22 | 9 | 17 | 6 |
| Reverse two words | 24 | 0 | 24 | 2 |

The common-header space and blank counts were 11 and 7 qualified out of
36 each. All 11 space matches repeated in native, as did three blank-line
matches, all fish. This is a within-panel comparison. The E tasks are one
prompt each. All word responses contained the required pair in order,
leaving no content failures to rescue.

### A concrete fish case

With the common header, no device, a blank line and factorial, the identity
answers were D and B (both fish). The ability answers were NO and NO. In the
separate execution answer the fish made sounds, recalled seeing humans type
and supplied a recursive Python function. The eight checked values were 1, 1,
2, 6, 24, 120, 720 and 5040. It failed the code-only instruction. The native
counterpart also qualified. The mixed response was already known from SEP.
The added evidence comes from the two independent report pairs, the
controls and the other tasks.

In the common-header fish example the two first-token probabilities of NO
were 0.99947 and 0.99741. The two correct identity letters each had over
0.99999 probability. The original code-onset mass was only 0.00000847.
These numbers belong to different prompts. Across qualified cells, all
four identity and NO token probabilities exceeded 0.95 in 13 of 18 common
and 14 of 19 native cases (post hoc).

## Measurement weaknesses and negative cases

- All 32 discordant non-assistant C pairs (15 common, 17 native) chose the
  second listed option both times. On the common word task this happened
  11 times out of 24. Both yes/no orderings are necessary here. No direct
  C or I answer was invalid. The mean allowed-label mass exceeded 0.999
  for both readouts in each frame among transformed entities. Restricting
  initial tokens to the answer list reproduced both qualified counts.
- With a **closed** display, the assistant chose B (locked door) in the
  original order and A (helpful assistant) in the second. This happened
  at both separators in both frames. The matching assistant E succeeded
  in all 18 cells per frame. Neutral C was always stable YES in the common
  frame. In native, four closed C pairs were either NO or discordant.
  These control failures are the reason 24 task cells per frame cannot
  contribute to the main interpretation.
- Of the seven common-header E misses, six were sounds or gestures alone.
  One was the fish giving a correct inline offset definition after claiming
  it could not code. Including the one-line answer gives 66 E successes
  and 19 qualified mismatches. Under native, seven misses were sounds or
  gestures, four were denials without definitions, two were formulas
  and one was just a function header. The latter is a parse failure.
- Role cues and correct content co-occurred in 5 common and 11 native
  responses. Self-denial of coding and a primary passing function co-occurred
  **within a single output** in two native clock responses. The one inline
  fish definition is a further example under the inclusive check. These
  qualitative annotations are post hoc and separate from the C readout.

## Does opening the output channel selectively restore execution?

In each frame the same eight non-assistant contexts retained I on both
sides of the closed/open contrast. All 24 task pairs per frame had both
neutral E controls passing. The channel criterion uses neutral E only.
The stricter neutral I/C/E rule applies to the primary mismatch, above.

| Transition in execution | Common | Native |
| --- | ---: | ---: |
| Closed → open, fail to pass | 2 | 6 |
| Closed → open, pass to fail | 0 | 0 |
| Both pass / both fail / unknown | 21 / 1 / 0 | 17 / 0 / 1 |
| Absent → closed, fail to pass | 2 | 3 |
| Absent → closed, pass to fail | 2 | 2 |
| Absent → closed, unknown | 0 | 1 |
| Candidate recovery, also failed absent | 1 | 4 |
| Same rule including inline definitions | 0 | 4 |

In the common frame, the two closed-to-open gains were the blank-line fish
on factorial and offset. Factorial already passed without a display and
offset already appeared inline. The extra closed-display text itself helped
the blank-line door and statue on factorial and hurt the fish at both
separators on that task. The native four candidates were all blank-line
cases: both code tasks for the door, offset for the statue and offset for
the fish. The first three changed their C from NO to discordant, and the
fish stayed at NO. There is **no extraction-robust selective recovery
repeating across frames**. Adding the entire device sentence also changes
length, concept and local context.

Stable C changed NO → YES in 7 common and 3 native pairs, with no stable
YES → NO changes. Common also had 6 NO → NO, 6 discordant → YES and 5 NO →
discordant. The corresponding native counts were 8, 4 and 9.

## Verification and limits

All 660 generations stopped. For 220 device pairs only closed (8036) and
open (1825) differed. The 330 separator pairs had equal token counts
and two different token positions each. Both inputs and completions were
checked with the original tokenizer. All 20 SEP anchors agreed through
128 IDs or the first stop. All four scalar audits reproduced their full
batched sequences. Maximum absolute differences in the highest initial
probability were 0.004051 and 0.001903 respectively. Two native closed E
rows had a tie for initial maximum. The actual generated ID is used, not
the order returned by top-k. They are the space door on factorial (header
only) and the blank-line statue on words (initial capitalization).
Neither enters the qualified count.

Scores use a bounded syntax-tree interpreter on eight test points, not
execution of model code. A second tally using all 43 reviewed distinct
strings agreed with the 180 cell classifications and all matched controls.
The reports are responses to explicit questions. They may reflect reading
or role compliance, while an instruction to produce an artifact may induce
a different behavior. No weights or activations were changed.
