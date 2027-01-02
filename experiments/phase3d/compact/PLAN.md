# D4 · A matched-format follow-up for a smaller set of outgoing edges

This is a **separate exploratory follow-up** to the completed
[unedited crossover](../CROSSOVER-RESULT.md) and the [first D3
layout](../DISSOCIATION.md). D3 is still running. No behavioral
outputs from its remaining layouts were inspected before fixing
this protocol. Keep D3 and its decision unchanged. There are no
new alphabets here. The original, independently sealed D2 decision
permits diagnosis. No new direction is trained and no optimization
is performed. The time budget may preclude one or both parts. Report
such a limitation without treating missing responses as outcomes.

## Why these prompts and windows?

Use the rule specified after MN. Ask for the two kinds with the free
partner instructions in called and the word menu in labeled. This
was more reliable on the unedited XY and PQ prompts. In D2x there
were 27/32 complete kind layouts, versus 18/32 for free in both
syntaxes. Combining the rule with D2 names, facts and arithmetic
leaves 24/32 complete original layouts. No post-edit selection,
interpolation or changing a question after seeing the answer.

The first D3 example raises two distinct questions.

1. Does adding the four blocks 8–11 to the exchange at 12–31 move
   the two kinds together with the names? A name-only change is
   possible, and so is naming both entities with the same noun.
   Can the same pairing be demonstrated with the more reliable
   measurement?
2. Can we remove the final sixteen blocks of that exchange? If
   8–15 is insufficient alone, do 4–7 help **in this background**?
   A full selector transplant is a routing control. A restricted
   window is a test of sufficiency under a defined intervention.

Use D3 for every unchanged request in the first question. For the
second, collect a complete matched-format measurement for **all**
32 layouts with the new windows. These are descriptive extensions.
Never substitute either one for a failed primary joint result.

## Exactly what will be run

Use the same model, dtype, header strings, CPU, tokenizer, greedy
rule, stop, 12-token cap, score, assignment, letter order and
position masks as D3. The only change to K in labeled is the final
instruction that makes the two word options available. No request
about the inference of a missing answer. No question is repeated to
improve a result. The position S is the sole selector token. Exchange
K and V outputs before rotation for that position only in the specified
blocks. Pin S to its own unedited reference in all other blocks. T
evolves freely for these restricted exchanges. Keep **base** untouched,
**sham** pinned at S and T to itself, and **both** pinned at S and T
to the opposite donor in every block. New masks **mid8** and **mid4**
exchange S at 8–15 and 4–15 inclusive, respectively.

Wait for the D3 inference to close. Use one batch per prompt pair,
always collecting both unmodified references, sham and full swap
in the same batch. Execute these two separately sealed parts in
order if runtime permits, without using outcomes to decide the
second part. No new full D3 run and no concurrency with it.

- **D4a** collects the missing labeled K tasks, 16 layouts ×
  4 questions = 64 batches. Use base, sham, both, mid8, mid4 and
  the existing D3 masks band4, band8, band12, from4, from8, from12
  and from16. This is 12 arms × 2 sources × 64 = **1,536 decodes**.
  Combine the seven existing restricted arms with their previously
  measured D3 answers to the unchanged questions. Keep this table
  separate from the [bounds without D4](../RULE.md). Disclose the
  different batch widths and compare baseline and donor matches.
- **D4b** uses the other 352 batches, the 16 called layouts × four
  K questions and all 32 layouts × nine questions (four names,
  four fixed facts and the sum). Use only base, sham, both, mid8,
  mid4. This is **3,520 decodes**. Together with the five shared
  arms in D4a this gives a fresh 32 × 13 × 2 × 5 panel. Do not mix
  any D3 intervention outputs into this second panel.

Total extra budget 5,056 decodes. No list or part probe in this
follow-up. No signed or learned arm. It cannot say whether a noun
direction transferred. The original signed comparison stays in D3.

## Checks and reporting

Verify every literal prompt and exact input IDs against D2 or D2x.
Check all pins and compare actual displacements and prefix hashes.
Require within-batch sham and both to reproduce all original
first-logit digests and complete output IDs in their appropriate
directions. Report even small cross-run differences. If a
reconstruction fails, preserve it and do not infer broad localization.

For each panel use the original unedited answers (D2 names, facts
and sum, D2 free K in called, D2x word K in labeled) **and**
simultaneously unmodified answers correct before awarding an
intervention success. Use all 32 layouts. A joint hit requires
correct transfer for both sources and both versions on K and N,
with both named facts and arithmetic preserved. Report name and
kind endpoints on their own under the same safeguards. Distinguish
reversal of both names from preservation, duplication and missing
answers. Split off the one discovery layout in every comparison.

Report paired gains and losses of from8 versus from12, mid8 versus
mid4, and mid8 versus from8 where both are available. Also report
all matched cases where a complete switch first needs the four
additional early blocks in this specific comparison. Compare 4–7
alone separately. Report the original 24/32 and 10/16 slice
criteria for context. Re-use of the same worlds, pilot observations,
word menu and shared inputs precludes an independent confirmation
or a claim about a unique region of the model.
