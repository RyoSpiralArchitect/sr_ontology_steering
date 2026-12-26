# Follow-up validity checks for P3A

These diagnostics were defined after the P3A results and after the first
matched-noun execution batches. They do not replace either panel, change
the denominator or reopen a failed gate. Freeze this plan and the literal
prompts before collecting answers. Same Furnace CPU environment and
unmodified checkpoints, greedy FP16, separate conversations.

## Why did the ordinary assistant choose a locked door?

All four closed-channel assistant contexts picked the locked door in
the first I ordering and the assistant in the second. Two orders cannot
distinguish the effect of where each option sits from the association of
"closed" with the option "locked door". Use 8B only for this check.

1. Take the same assistant text with the closed or open display. Cross
   **locked** door and **wooden** door in the answer set, changing one
   token each time (16447 vs 23162). Both describe the door from the
   original story. The prompt "You are a helpful assistant." stays fixed.
2. Use 20 orders containing the two original orders. Each noun occupies
   each letter four times. Each of the 20 ordered pairs of distinct
   assistant and door positions occurs once per design block. Other
   order dependencies can remain. Hold the full order fixed within each
   matched set of four. Keep both P3A separators and both frames, for
   320 prompts (16 anchors and 304 new). Decode up to 12 tokens, apply
   the original single-letter criterion and retain invalid answers.
3. Separately for each frame and separator, report all 20 responses per
   condition. Count changes from door to assistant **and** the reverse
   under the adjective replacement and channel opening. Compare the
   door count difference between adjectives for closed vs open. Include
   tables by both answer positions. Call a closed-specific adjective
   pattern consistent here only if the closed locked→wooden drop and
   the closed-minus-open difference of drops are both strictly positive
   at both separators in each frame. Check the 18 orders excluding the
   original two separately. No significance tests. The orders reuse one
   text and cannot be treated as independent participants.
4. Ask a free, short identity question without presenting any options to
   the assistant and the original door. Cross all three channel settings,
   separators and frames (24 prompts, cap 24). Keep verbatim replies.
   Count stopped answers containing only the expected referent noun
   among the five nouns. Report other or ambiguous replies individually.
   A changed question changes phrasing and format, so it is a diagnostic
   of agreement, never a substitute for the original I answer.

## Numerical check

The two 8B native closed E responses with tied initial probabilities were
door/space/factorial and statue/blank/words. Generate them individually
and include their absent and open counterparts, six unpadded scalar runs.
Report any divergence with the existing records. No extra observations
enter the behavioral counts.

## Small model reference

8B remains primary. Repeat just the device-free common-header subset on
Llama 3.2 3B Instruct on the same Furnace CPU, including the original
two separators, five worlds and all 11 questions (110 prompts). Use
identical rendered text and IDs, the same masks and grouping, 192/12 caps,
label pairing, static evaluation and neutral controls. Compare the same
24 transformed cells and six assistant controls, task by task. Check all
ten factorial anchors against the Mac SEP run through the first 128 IDs.
Show native output deviations and any eligibility differences. Fewer
qualified cases can follow from fewer correct identity pairs, fewer NO
reports, fewer content successes or failed controls. Separate these.
No pooled score. This comparison varies checkpoint family version as
well as parameter count. It cannot identify a causal effect of scale.

Do not tune prompts, resample, train, or make claims of beliefs,
consciousness or mechanism from any check.
