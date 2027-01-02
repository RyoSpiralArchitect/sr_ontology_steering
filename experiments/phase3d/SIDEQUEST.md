# Fish and clock · A side quest in role assignment

A fish and a clock have names. The world says which one is you. Can
we move that assignment, in both directions, while the two names
still refer to the same things?

We are pausing here. The original project asks whether the fish can
be steered into writing correct code or explaining that it cannot.
The role experiment supplies a useful control for that question.
If coding changes along with the claimed identity, ask whether the
intervention changed the assignment, the facts, or the ability to
answer the question. A return to this branch of inquiry would need
new letters and entities, independently varied wording and answer
formats, and successful unedited answers in both directions.

## How we got here

- [3A](../phase3a/RESULT.md) and [3B](../phase3b/RESULT.md) compared
  what a role says it can do, what it predicts, and what it delivers.
  A capability answer can change while the function stays identical.
- [3C](../phase3c/RESULT.md) followed a word and an assignment. The
  learned transfer direction failed the joint test. Untouched answers
  about the other entity were already unreliable.
- [3D](RESULT.md) tested the wording first. A paired readout identified
  the fish at blocks 4–7 in 32 of 32 layouts. Directly exchanging only
  those blocks yielded zero joint swaps. At blocks 4–31 the actual
  opposite assignment supplied keys and values at the designated letter.
  Both roles switched in 13 of 32 layouts, including 13 of 15 eligible.
  Adding the fitted direction did not produce any joint swaps.
- [Follow-up](compact/RESULT.md) matched the question to the wording.
  The longer exchange passed 22 of 32, including 22 of 24 eligible.
  It reused unchanged answers. The shorter 8–15 exchange passed 17 of
  32 with freshly generated edited answers. The broad criterion failed.

### A revealing asymmetry

In `XY/called/1/1/native`, Y is the fish and X is the clock. Each
cell below combines answers from separate requests. Indices start at 0.

| Blocks exchanged | Self | Other | X and Y queried directly |
| --- | --- | --- | --- |
| None | Y fish | X clock | clock, fish |
| 8–11 | Y clock | X fish | clock, fish |
| 12–15 | X fish | Y clock | clock, fish |
| 8–15 | X clock | Y fish | clock, fish |

We picked this example after seeing the two short masks. The full
pattern occurred in one of 55 eligible directions and zero of 24
eligible reciprocal pairs. Starting from the clock, the 8–15 exchange
gave Y for both names. This is weak evidence for any general division
of labor between blocks. Neither the word trace nor the role exchanges
establish where the fish's coding behavior is controlled.

## Recount the results from a clean checkout

From the repository root, use Python 3.12 with the standard library.

```sh
python3 -ISB experiments/phase3d/role_summary.py
python3 -ISB experiments/phase3d/test_role_summary.py
```

[The public table](role_answers.csv) contains 1,408 rows of normalized
outcomes. Each row represents one assignment and intervention in one
panel, with 13 separate answers condensed into seven fields. `N` is a
name and `K` a kind. `F` refers to the first and second letters in
alphabetical order. `A` is the arithmetic check. A question mark means
the two replies did not agree, a reply was invalid or incomplete, or
there was a tie. A tied capitalization counts as a failure even when
the printed word is correct. The table omits tokens and probabilities.

- `dissociation` uses the original questions. `supplement` uses the
  wording-dependent questions. `compact` uses the short exchanges.
  Panels share layouts and some responses. Do not pool them.
- `base` reports eligibility. The original and concurrent baseline
  decisions agreed in this record. The full analysis requires both.
  Other rows must exchange both names and kinds, preserving both fixed
  facts and the sum. A reciprocal pass requires both assignments.
- `band4`, `band8` and `band12` are four-block exchanges beginning at
  the given block. `from` extends through 31 and `mid` through 15.
  `both` is a full exchange of selector and suffix. `role_4` and
  `role` are fitted directions applied at the selector in 4–7 and
  throughout the selector and suffix, respectively.

The recount verifies the arithmetic and the counterexample from the
published normalized answers. It cannot verify the underlying model
outputs. Use the [full reproduction guide](REPRODUCE.md) for a new
run. The original raw archives stay outside Git. To compare this
subset with the original derived tables when available, add
`--tables target/phase3d/tables` to the first command.
