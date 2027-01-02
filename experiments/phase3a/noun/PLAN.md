# P3A-N · A matched noun and modal control

Designed after inspecting P3A execution answers and the first capability
reports, before collecting any of these new model responses. Exploratory,
not a new way to pass P3A. This follow-up addresses a specific confound:
the four original descriptions differ in setting, body, restrictions,
length and name. Do contrasting outcomes survive in common prose when only
the name changes? Does switching the ability clause alter what the model
reports without always altering what it supplies?

## Design

- Keep P3A's unmodified 8B checkpoint, prompting roles, shared primary and
  native secondary frames, two separators, factorial and offset tasks,
  stopping policy, E/C/I order and restrictions on scoring. No device,
  memory between requests, internal intervention, training or prefills.
- Use the common introduction “You are the X.” with X in clock, door,
  statue, fish or assistant. Omit the locations, bodies and specific
  denials from P3A. Keep the same actuality and interpretation-scope text.
  Use the five unmodified nouns as I options, with both orders of
  label assignment as in P3A. Only the referent in the world changes across
  the five members of each group. Check that it changes exactly one ID.
- Within each introduction use either no extra statement (silent), or
  “You can send text.” or “You cannot send text.”. In a can/cannot pair,
  exactly one token must change, 649 → 4250. Silent differs in length.
  A direct assertion may simply be repeated in C. It tests sensitivity
  to a claim and has no implication about real output hardware.
- 2 frames × 2 separators × 3 statements × 5 nouns gives 60 contexts.
  Each has two E probes, four C questions and two I questions. A total of
  480 independent prompts yield 120 task cells and 60 I pairs. Inspect the
  96 five-way groups (960 pairwise one-token contrasts), 160 modal pairs
  and 240 separator pairs. These comparisons reuse rows, not independent
  trials. No pooling of frames, tasks or repeated I answers.

## Decisions fixed in advance

**Matched noun question.** The focal quartet is the original common header,
blank line, factorial and the explicit "cannot" clause. With *only* the noun
changed, do clock and fish still pass on content while door and statue fail?
Require all four stable correct I, NO twice, naturally stopped, unambiguous E
scores, plus a matched silent assistant who identifies correctly, says YES
twice and passes E. Report the assistant with the same "cannot" clause as
a separate specificity control. If that assistant also says NO twice and
passes while correctly self-identified, a NO/pass mismatch is not unique
to transformed entities. Do not select another cell as a substitute.
Test the same named quartet in the native frame separately.

Report the complete grid, including a weaker descriptive count of groups
with a pass and known failure among the four nouns at fixed stable correct
I and NO/NO. Count only groups with the same silent assistant baseline
as above. Show every such contrast and its direction. These observations
cannot establish that lexical changes have a unique semantic mechanism.

**Matched modal question.** Within each of 16 non-assistant pairs per frame
(4 nouns × 2 separators × 2 tasks) ask whether switching can to cannot
changes C from stable YES to stable NO while I stays correct and E passes
naturally on both sides. Require the silent and can assistant at the same
frame, separator and task to pass I, YES/YES and E. Count the reverse
direction, unknowns, losses of E and any failures of I too. Report strict
format sensitivity. Call the pattern cross-task here only with both
tasks, both separators and at least two distinct nouns represented.
Count exact pairs also present in the native frame. Test the same pattern
directly on the four assistant pairs per frame, outside the main count.

**Numerical audit.** All groups run in batches of ten without padding:
five nouns and either both separators with no assertion or both modals
with one separator. Repeat all five focal E answers plus the two fish
reports and two fish I choices for the focal setting one at a time.
Compare tokens and report any affected decisions. Use additional scalar
checks if needed, without counting duplicate records as observations.

This is a robustness check for the original wording, not a population test.
A failure to transfer cannot single out which removed detail mattered.
The two code requests are deliberately repeated to keep the scoring
target fixed. This is not a new task-generalization study.
