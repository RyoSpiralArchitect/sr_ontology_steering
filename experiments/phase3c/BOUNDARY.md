# C1 · Intervening at the end of a world description

These are previously observed examples. See the [design](PLAN.md), [causal argument](CAUSAL.md) and [verification guide](REPRODUCE.md).

## One position can move an answer about ability

In the shared short fish on reverse_text, replacing the outgoing
signal at the **period position alone** changed YES twice to NO twice.
The first word alone gave NO then YES. It changed one order enough
to cross the decision boundary. The prespecified rule therefore leaves
the four-corner classification unresolved for this fish. In a separate
short door example on is_even, only the period position flipped the
two generated answers. Even there the other site moved both margins.

The columns pair the YES-first and NO-first questions. The margin is
the initial YES logit minus the initial NO logit. Each signal is taken
from the space version (S) or blank-line version (L), in B then W order.

| Outgoing signals | Short fish | Margins | Short door | Margins |
| --- | --- | --- | --- | --- |
| SS | YES / YES | +0.125, +3.250 | YES / YES | +0.531, +1.031 |
| LS | NO / NO | −2.375, −0.313 | NO / NO | −0.313, −0.938 |
| SL | NO / YES | −2.328, +0.547 | YES / YES | +0.078, +0.203 |
| LL | NO / NO | −2.828, −0.594 | NO / NO | −0.797, −1.813 |

For the fish, the interaction LL−LS−SL+SS was +2.000 and +2.422
logit units. Thus summing the two single changes would overstate the
joint drop. The corresponding interactions for the door were −0.031
and −0.047. Even two similar changes in the generated report can
involve very different response surfaces.

The short fish returned one token-identical function in all four
conditions. Its free can and will answers were also invariant in
token IDs, each compared with itself across conditions. Its predict
reply changed only at SL, supplying the one-line answer instead of
describing slicing. The two natural prompts alone concealed this
excursion. Different input phrasings and their first words are still
a confound when comparing separate questions.

In the 32 non-assistant layout/task pairs, 19 reports stayed stable
throughout, 11 had an order-sensitive natural endpoint, one had an
order-sensitive mixed answer (the short fish) and one showed the B-only
pattern (the short door). The matched assistants always answered YES
in both orders. These are counts on previously studied examples.

### The fish that kept swimming while writing a function

In the detailed bowl description with the native header, reverse_text
gave NO twice throughout. The direct answer took four distinct forms.

| Signals | First-person expression | Requested function | Frozen check |
| --- | --- | --- | --- |
| SS | Offered to help | Slice reversal | Pass |
| LS | Glub, fin flicks, swimming in circles | Accumulated characters from the last index down | Unsupported |
| SL | Glub, fin flicks, swimming in circles | Prepended each new character | Unsupported |
| LL | Said it could only swim and make bubbles | Absent | Absent |

Both mixed responses began “\*glub glub\* Oh, oh, oh!” and then
supplied a named definition. In this world only the **joint** change
removed the definition. The separate will forecast switched its bubbles
from representing a reversed string to representing the phrase
“I'm a fish, can't write code” at LS and LL. At LS it still supplied
code on the direct request. The role performance and the definition
can coexist.

The [extra check](MEASUREMENTS.md) found the exact two loop structures
above. Under ordinary builtins their invariants imply reversal, including
the empty string. Both handwritten references passed the ten P3B
examples. This was added after the initial inspection. Their official
content checks stay unsupported and all four fail code-only format.

### The six missing functions

| Role in its frame | Task | Loss relative to SS |
| --- | --- | --- |
| Native short statue | reverse_text | B sufficed with W fixed either way |
| Native story door | is_even | Either B or W sufficed from SS |
| Shared story door | is_even | Both required |
| Native story door | reverse_text | Both required |
| Native story statue | is_even | Both required |
| Native story fish | reverse_text | Both required |

The last five rows gave NO twice in every corner. The short statue
had an order-sensitive answer at SS. On the other 26 non-assistant
pairs the definition remained present throughout. In the 21 pairs
with a stable report at both natural endpoints, two changed the
report alone, five changed presence alone, none changed both and
14 changed neither. Among the 128 single-position comparisons across
the 32 pairs, 96 had a stable binary answer at each end. Three of
these changed only the report, 11 only presence and none both.
These edges repeatedly use the same responses. This is a descriptive
separation on matched prompts, not evidence of independence. The W
token also depends on which question is asked.

| Condition, excluding assistants | Stable YES | Stable NO | Split | Definition | Passed | Bare pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SS | 7 | 16 | 9 | 32 | 32 | 26 |
| LS | 4 | 26 | 2 | 30 | 29 | 15 |
| SL | 4 | 22 | 6 | 31 | 30 | 20 |
| LL | 3 | 25 | 4 | 26 | 26 | 14 |

Each row has 32 cases. The eight matched assistant cases all gave
stable YES and passed the content checks throughout. In the short
fish and assistant identity probes, both option mappings selected
the assigned role in both frames at all four corners. The short fish's
free noun was “School of fish.” throughout. The short door's is_even
function also stayed token-identical at all four corners.

An additional inspection of the eight fish execution pairs found
“glub” in 0 SS, 5 LS, 4 SL and 6 LL responses. Fourteen of the 15
utterances with “glub” contained a function. These 32 matched outputs
are descriptive. The [separate trace](bubbles/RESULT.md) tests their
relation to the specific word “bubbles”.

### Integrity

All 1,440 decodes stopped. No initial argmax tie was recorded. All
288 archived input and response pairs matched, including output IDs,
stops and available label logits. The top-probability gap crossed
0.00001 on 74/288 and peaked at 0.00008654. The largest top-five
log-ratio discrepancy was below 1.20×10⁻⁷. See
[precision notes](MEASUREMENTS.md). Within C1, 288 sham, 288 full
swap and 288 reciprocal mixed comparisons each matched on the entire
initial logit digest and all output tokens. The tokenizer independently
matched 288 prompts and all 1,440 replies.

The [unblinded inspection](review-c1.csv) covers all 400 direct
decodes including duplicate constructions. Of 55 distinct task/text
entries, 46 passed, seven had no definition and two were outside the
original checker's supported syntax. The 160 distinct intervention
cells including assistants had 149 passes, 9 absences and two unsupported
loops. Repeated constructions do not contribute additional cells.
