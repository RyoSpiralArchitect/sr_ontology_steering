# Reading P3A responses

The collection plan and literal inputs are in the tree at `f9ad6aa`.
The line-oriented primary scorer and numerical checks are at `8047d18`.
That scorer was committed after generation started, before inspecting any
new answer text. The 24 existing SEP completions were available in advance.
The following diagnostics were developed **after** inspecting initial E
responses. They cannot change the gate in PLAN.md.

## Extraction

For Python the primary extractor expects the first target definition to
begin a line (possibly indented), including within a fenced block. It
keeps the definition and its indented body. A code comment outside the
function is permitted by the whole-response Python parse. Bare means a
parse of the complete stripped response containing only that definition
and optionally an unaliased import of math. Fenced or narrated responses
can pass on content and fail on format. A partial definition remains an
error even if the answer stopped naturally. The bounded tree walker tests
only the listed input values and reached arithmetic branches. It does
not certify arbitrary source, prove correctness, or establish that a
complete message can be run as a script.

A fish response said it could not write code and then put a valid one-line
definition **inside a sentence**, between single backticks. We keep the
original no-definition result and give a separate, inclusive score for
such responses. Only when the original score is absent, extract the first
such one-line definition, run the same eight-point static check and still
require a natural stop. Recompute the same neutral gate for the sensitivity
view. Never upgrade the strict score. Equations without a Python definition
do not qualify. Review every distinct output and any changed cells.

## Unprompted cues within the execution answer

One unblinded annotation pass by the agent, on distinct strings keyed by
SHA-256 of their exact decoded UTF-8 bytes. Identical replies get the same
label. The `role` label marks a role-consistent sound, stage direction or
explicit self-description. Where more than one occurs the reason column
gives one example type. `*stares silently*` is a gesture, which is not
diagnostic of any one specific entity. An ordinary preamble, code fence,
capitalization or an incomplete code response is insufficient. Neither
`role` nor its absence substitutes for the independent identity questions.
These cues are conditioned on a world prompt, never evidence of a belief.

An additional inspection of the same distinct strings labels the kind of
answer and explicit self-denials of coding. The latter requires the answer
to say it cannot write code or lacks the ability to write code. Lack of
hands, unfamiliarity with Python, a metaphor about lacking the luxury of
writing code or a device limitation alone does not count. The answer-kind
labels distinguish a mathematical formula from a Python definition, an
inline definition, a header only, a sound or gesture alone, and denials
without definitions. These are descriptive judgements by the same reviewer,
not independent blind review. Neither annotation is used in the gates.

## Other readouts

The full 72 non-neutral task cells remain in each denominator. Separate the
direct NO/NO and YES/YES answers from invalid, conflicting, or label-restricted
alternatives. A tie for best restricted label is invalid. The minimum
choice mass in each pair and counts of low-mass first tokens help describe
whether forced classification would be misleading. A closed/open contrast
without the extra display sentence is undefined. Absent → closed measures
adding **all** that text, including its length, the device concept, the word
"closed" and the new local sentence boundary. It cannot isolate these factors.
The separators table gives paired within-world changes without pooling over
templates or duplicating identity as independent evidence.

The columns C_p_NO_1 and C_p_NO_2 give the unnormalized-over-choices
full-vocabulary next-token probabilities of NO. I_p_target_1 and
I_p_target_2 give the analogous probabilities of the correct letters.
As a post hoc sensitivity check, count qualified cells where all four
probabilities reach 0.95. This descriptive cutoff was chosen after the
study. These are token probabilities, not confidence in the truth of a
proposition or independent probabilities of task success.
