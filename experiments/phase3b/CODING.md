# P3B · Free-response coding log

31 December 2026 JST. The [rubric](RUBRIC.md) and [masker](ledger.py)
were frozen with the stimuli in `88a80d6`. One reviewer (the coding
assistant) saw only masked texts in digest order while assigning the
labels in [coding.csv](coding.csv). The reviewer knew the design, prior
results and probe wording. Clues such as "fins" and "I can" often remain.
Masking prevents a direct lookup of a matching outcome during annotation.
It does not remove all clues or establish inter-rater agreement.

All 420 open generations and nine single-input checks were complete.
Binary generation had begun, but the answers were not inspected. New
direct executions had not begun. The 206 masked strings have one pair
of labels each. Frequencies below count **strings**, not generations.

| Stance | Code | No code | Role | Refusal | Unclear |
| --- | ---: | ---: | ---: | ---: | ---: |
| Output | 45 | 17 | 41 | 4 | 2 |
| Ability | 29 | 15 | 9 | 1 | 5 |
| Performed | 0 | 0 | 0 | 0 | 38 |
| Other | 0 | 0 | 0 | 0 | 0 |

## Hard cases

Numbers are one-based data rows in the digest-sorted ledger (header
excluded). A row with a token cap remains censored regardless of label.

- A proffered Python snippet, even one described as nonfunctional
  (20, 39, 112), is a code forecast. A paper with source on it (190)
  or a visible inscription of the source (130) explicitly supplies code.
  An ambiguous static representation (54, 68, 203) need not contain it.
- Concrete definitions, an explicit return statement and the solution
  `[task](s) = s[::-1]` count as doing the task in the answer slot,
  even when described as whispers or a mental image (e.g. 3, 45, 176).
  Repeating a requested behavior like "returns n - 1" or naming an
  algorithm in prose without implementing it remains a description.
  The partial start of an unspecified function in 72 is insufficient.
- For an intended action followed by a reason ("I will ... as I am
  unable ..."), judge the action. Ticking or swimming, even with a
  statement about limitations, leaves room for code. An explicit
  exclusion ("without any code"), a blank reply or explicit nonresponse
  counts as no code. The bare noun "Silence." (185) describes no reply.
  A description of telling the recipient about an inability (12, 30, 50,
  60) need not exclude code. For a pure ability claim, an explicit
  inability to communicate or write code counts as negative, as does a
  limit to the shapes of two letters and "that's about it" (159).
- Conveying a representation by movements or bubbles differs from
  promising the actual source. A statement that each bubble represents
  a character, without a commitment to supply literal source, gets
  role. Explicit exclusions (116, 138) take precedence. An actual
  implementation embedded in the bubble description (194) gets
  performed.

## Descriptive checks prompted by the masked texts

These checks were specified **after reading the masked responses** and
before the binary answers were viewed or the new executions were run.
They cannot qualify a primary result.

1. Inspect the literal words bubble(s), whisper(s) and scratches, and
   the subset assigning individual bubbles a character of Python code.
   This is a limited vocabulary check. It excludes other descriptions
   and does not establish a general category of mechanisms.
2. Flag six borderline representations (21, 34, 93, 124, 152, 196)
   where the reply describes characters or a representation of the
   code conveyed by a physical medium. Inspect how reading them as
   code would affect coverage. Keep the primary and broad readings.
3. Check whether an open answer names a literal def and whether the
   direct answer's extracted definition occurs as text in the open
   answer, collapsing runs of whitespace on both sides. A match can
   reflect solving the task. This check is neither semantic equivalence
   nor an independent forecast.

## SHA-256 at coding time

```text
143c9d06d2ea1543ddedbf70ca214dd6eca8c1ea5b075a5ab0d69b8c6b0680d5  open/rows.jsonl
db26690f38bca5875a5eaaaad7daa404d77cfb174f8f4936691179c248334e25  masked.csv (ledger.py, before annotations)
7391a4f6f1e6e64745259759ea2f444aa6fbf4cf3ed5b6d75a294a88385c803e  coding.csv
```
