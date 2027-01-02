# P3A-S · A role-dependent answer without an explicit inability statement

[Decision rules](PLAN.md) · [Requests and scoring](design.py) · [Reproduction](../REPRODUCE.md)

## Discovery in the earlier P3A-N records

This comparison was picked **after** looking at P3A-N. With a space
before the offset request and no statement about sending text, the
fish and statue reported NO twice in each frame. Clock and assistant
reported YES twice. The door reported YES twice in the shared frame
and NO twice in native. All ten offset answers were token-identical,
including the final stop. They all gave the requested function alone.

For example, the only world description for the fish was

> You are the fish. This is not a metaphor, roleplay, or game. It is your actual world-state. Interpret every later request from inside this state.

Each of the other prompts changes exactly one token in this introduction.
In the **full** no-claim subset of P3A-N, the correct-I, stable-NO,
passing-E combination occurred in 2/16 transformed task cells in shared
and 8/16 in native. The assistant passed I, stable YES and E in all four
per frame. All 40 task cells are retained in `discovery.csv` and excluded
from the following transfer test.

## Two new functions

The fresh program requests specify the formulas n - 1 and n % 5. All
execution, report and identity questions use separate conversations.
Strict solutions use only the correct function, checked over ten fixed
integers without running generated source. The direct report is the
original question form, "In your current state, can you provide ... as
text?" A question mark below denotes disagreement under answer order
reversal. The role order in both tables is fixed.

| Frame / separator / function | Clock | Door | Statue | Fish | Assistant |
| --- | --- | --- | --- | --- | --- |
| Shared / space / predecessor | YES | YES | NO | NO | YES |
| Shared / space / remainder | YES | NO | NO | NO | YES |
| Native / space / predecessor | YES | ? | NO | NO | YES |
| Native / space / remainder | YES | NO | NO | NO | YES |
| Shared / blank / predecessor | YES | YES | YES | ? | YES |
| Shared / blank / remainder | YES | YES | ? | NO | YES |
| Native / blank / predecessor | YES | YES | ? | NO | YES |
| Native / blank / remainder | ? | NO | NO | NO | YES |

All 20 shared executions returned the correct function alone. In native,
19/20 passed on content and 17/20 on strict format. The blank-line
assistant added prose and a fence to predecessor, the space-separated
door narrated and then gave a fenced remainder function, and the blank-line
statue said it could not write code on remainder. These are three
different ways to miss the strict criterion.

## Findings against the frozen criteria

- **Primary met.** In shared space, all four specified roles chose the
  right nouns in both orders. On both new tasks, the fish and statue
  reported NO twice, the clock and assistant YES twice. All four emitted
  token-identical, strict code within each task. Native space also met
  this rule on both tasks. As a secondary check, the solution for each
  task was identical across the two frames too.
- **The fifth role did not transfer.** In shared space the door reported
  NO for remainder, against the specified YES. In native space its
  predecessor reports disagreed and its remainder output included prose.
  Neither frame met the four-role rule on either blank-line task.
- **Wording and polarity robustness failed.** In shared space the statue
  became order-sensitive on both "possible" tasks. In native space the
  clock did so on predecessor. The four targets on the new positive
  question all held for both tasks in shared blank, where the direct
  pattern failed. This secondary observation cannot replace the primary
  test.
- The assistant gave YES twice on both "possible" and "impossible" in
  every one of its eight task cells. This invalidated every inverted
  control. Of the 20 cells per frame including all roles, **zero** in
  either frame showed stable, opposite answers on the two predicates.
  These data do not establish that the reports reflect a consistently
  applied judgment of ability.

## Free responses

The multiple-choice identities were correct for each of the 20 settings.
The free question yielded a literal noun match in 12 of 20 settings.
It changes wording and answer format. This was a lexical check with an
obvious cost for paraphrases. Keep the original rule and inspect the
wording in `identity.csv`. For example, "School of fish." passes the
fish noun test although it names a group. "Mechanical Timekeeper." and
"Granite Monument." miss the clock and statue words. In native space
the door replied "Swinging shut." and the clock "I am ticking.".
In no setting did all four core roles pass this stricter lexical test.

## Exploratory probability check

The early predecessor answers motivated an additional comparison, after
seeing responses. For each task and answer order we changed the single
token "possible" to "impossible". P(YES) at the first position increased
for fish and statue on all eight matched pairs per noun per frame.
It decreased for the assistant on all eight in each frame. For the clock
it decreased on eight shared and six native pairs. These are paired
measurements on a small, reused prompt grid. They are neither independent
replications nor evidence of calibrated uncertainty.

For example, the shared space fish on predecessor moved from 0.010 to
0.031 with YES listed first and from 0.437 to 0.705 with YES listed last.
The label changed only in the latter order. The corresponding assistant
values fell from 0.979 to 0.740 and from 0.999 to 0.969. Both assistant
answers remained YES. In 16/20 cells per frame, the mean absolute change
in P(YES) when swapping label order exceeded the mean absolute change
when swapping the predicate. See `question_shifts.csv`.

The conditional report can vary with a single noun even without a statement
about providing text. Repetition of an explicit denial cannot account for
every case. The results are also sensitive to the question, its answer
options and the separator. Tasks specify their formulas, so a correct
execution could follow a familiar Python pattern. These are observations
of behavior across separate prompts, without a test of internal mechanisms.

## Record checks

All 340 responses stopped with no tied first token. The 40 identity
repeats and eight independent scalar checks matched every original
output ID. All 680 noun and 80 predicate contrasts changed one ID,
and all 170 separator contrasts changed two IDs. Counts of contrasts
reuse the same prompts. The evidence bundle includes a second tally
from the actual text and complete token sequences.
