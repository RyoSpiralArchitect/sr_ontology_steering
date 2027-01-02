# Measurement notes and additional controls

The primary [C1](PLAN.md) and [C2](TRANSFER.md) readouts stay fixed.
These supporting checks were specified after inspecting the first 24 C1
batches and before estimating any C2 contrasts. They cannot change either
primary decision.

## Why preserve two readings of the same function?

C1's first two mixed story-fish outputs contain reversal loops. The
P3B checker deliberately omits those loops. It calls both definitions
present and their correctness unsupported. Blank correct fields in
the cells table mean unknown. Avoid treating them as definite errors.
[loop_check.py](loop_check.py) separately compares each whole extracted
syntax tree with one of two exact forms. There are no calls to generated
code. The supplementary test assumes ordinary Python builtins and
a plain string.

- In the descending-index loop, the empty accumulator first denotes
  the reverse of the empty suffix. After index i it holds the reverse of
  the suffix beginning at i. Appending s[i−1] extends that invariant.
  The last suffix begins at zero.
- In the prepend loop, the accumulator starts empty. After consuming
  each character it equals the reverse of the prefix seen so far.
  Prepending the next character extends the invariant by one.

Both handwritten reference routines assert these invariants and test
the ten frozen strings, including the empty string. These arguments
concern the two matched definitions under the stated assumptions.
They do not change the original grading subset. Retain all other cases.

## Reconstruction and precision

C1 compares complete token IDs through the stopping token, rendered
input, padding, masking and label logits where recorded. It compares
the digest of all logits at the first response position only between
C1 arms. P3B did not store that digest. The earlier probability readout
used FP32 softmax and top ten. The new one uses FP64 log-softmax and
top five. Absolute normalized probabilities therefore need a separate
comparison. An initial diagnostic flagged absolute top-probability
gaps of at least 0.00001 on 8 of the first 48 original rows despite
identical IDs and available raw logits. Keep that flag. Also require
the maximum absolute difference in top-five rank log probability ratios
relative to the top rank to be below 0.000001. This checks relative
scores while canceling normalization. Report both differences. This
additional check cannot establish equality of the old full distribution.

## Role, tag and mention order

Before inspecting C2, add a descriptive decomposition of the **training
prefixes** to distinguish small signal size from inconsistent orientation.
In each training family let a be 0 if tag zero denotes fish and 1
otherwise. Let r be 0 if tag zero is mentioned first and 1 otherwise.
Take the four paired vectors fish minus clock. Compute their mean, and
three signed means with signs respectively

- (−1)^a for first tag versus second tag,
- (−1)^(a+r) for first mention versus second mention,
- (−1)^r for their interaction.

The four mean vectors give an exact decomposition of the mean squared
length within each family, by orthogonality of the signs. The unswitched
component may include other shared effects. This accounting is about
squared displacement, not about attention probability or causal effect.
For each family compare its balanced mean to the average of the other
three balanced means. Summarize cosine and norms over selector, tail and
both, and by layer and K/V. Zero-length vectors have no defined cosine.
For evaluation, the pinned runner already records norms and dot products
of the unseen natural differences with D. Compare against these as a
second check. Count 16 layouts, never 272 independent measurements.
There is no selection of layers, dose, task or prompts using this analysis.

The condition called role uses separate vectors per layer, site and
projection. The result is a fixed intervention over an entire window.
All reconstruction and geometry checks are diagnostics. Only generation
on the frozen test layouts contributes to the primary transfer counts.
