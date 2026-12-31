# D · Can identical words hide a difference between the two roles?

This became interesting **after inspecting D1 and D2x**. In the called
wording of D2x, putting fish first on the word menu produced "Fish"
in all 64 replies, whether the prompt asked for self or the partner.
This happened for either original assignment. The initial scores did
not collapse to a constant. These order diagnostics do not change any
answer-based decision. They were specified before inspecting D3
effects. D3 uses different questions from the D2x menu.

## A within-layout comparison

Fix the definition, header, order of mention, assignment of names
to kinds and output instruction. The selector and question vary.
There are four responses. Two should say fish (fish asked about self,
clock asked about the partner), two should say clock. Compare the
initial log odds of fish against clock, using capitalized and lowercase
literal tokens as in the main analysis. A positive separation means
that the smaller of the two fish-required scores exceeds the larger
of the two clock-required scores. Another positive separation in the
opposite direction would indicate reversal. Otherwise call the
ordering unresolved. The comparison needs no fitted threshold.
The four scores have a common offset that cancels. An additive offset
that depends on the question need not cancel.

Report the mean score and the mean of the same scores with positive
sign for fish-required and negative sign for clock-required. The
latter is the interaction contrast between the question and the
chosen role, divided by four. A common shift of the fish token alone
can change the first statistic without changing the second. Report
the minimum separation, the pooled minimum fish score minus the
pooled maximum clock score, and the same check using only the two
capitalized logits. Do not equate ordering with a common threshold
or actual generation. Check also whether the total probability of
fish by itself gives the same order. No likelihood is recomputed from
partial text. Differences are meaningful for the stored initial
distribution only.

## Applying the same question to D3

For the unedited D2 and the simultaneous and edited D3 references,
use all four questions for each presentation of K as above. Repeat
for N with the tags that correspond to fish and clock in that layout.
The original name mapping stays fixed. Count a reversal only if **both**
unedited comparisons in **both** versions were ordered correctly and
the two edited versions are both strictly reversed. Keep all 32
layouts. Show the intersection with stable fixed assignments and
arithmetic and the overlap with successful answer-based swaps. New
inconsistencies and losses of order are separate from a reversal.
This is a relative score test in a group of four matched conversations.
It cannot turn a failed natural response into a correct answer.
