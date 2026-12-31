# Do the first-step distributions exchange roles?

A descriptive question added **during C2**, after reading the first
17 batches (XY/0/0/shared). On the free noun prompt for that layout,
the role edit exchanged Fish and Clock, yet the clock baseline on the
two-choice self prompt was sensitive to answer order. Keep the primary
[reciprocal test](TRANSFER.md) unchanged. Use only the KL divergences
already computed by the runner. No model calls, new choices of dose
or fitted directions. Report the first layout separately, all 16,
the remaining 15 and the eight PQ layouts. The last two overlap.
Their responses have not been consulted to formulate this diagnostic.

## A contrast that cancels a common response

For one question in one order and layout let F and C denote the two
unedited next-token distributions. Let U and V be the corresponding
edited distributions, starting with the fish and clock prompts
respectively. The stored KL direction is unedited reference to edited
recipient, in nats. Compare the total loss under the original pairing
to that under the exchanged pairing.

    own     = KL(F || U) + KL(C || V)
    crossed = KL(C || U) + KL(F || V)
    S       = own − crossed = sum_i (F_i − C_i) log(V_i / U_i)
    J       = KL(F || C) + KL(C || F)

The equality follows by expanding the four KL terms. Reference entropy
terms cancel. Higher S favors matching each output to the opposite
reference. An untouched pair gives −J. A complete swap gives +J.
If U and V are identical, S is zero even when both recipients change
substantially. Adding the same vector to both initial logit vectors
cannot change S because normalization offsets are constant across
tokens and the mass difference sums to zero. A zero score does not
imply identical distributions. Magnitudes can exceed J and S has no
fixed range. Avoid ratios that amplify tiny natural differences.

## Checks and reporting

- Check both KLs for each sham and complete swap against the source
  records. Complementary selector and tail swaps must exchange the
  two KL columns as well as the generated IDs and logits. Thus their
  S values are negatives. Count either construction only once when
  making a causal claim.
- Count a reversal if S exceeds 1e-10 nat. Also show whether *each*
  edited recipient reduces KL from its opposite reference relative to
  the unedited recipient by more than 1e-10 nat. A shift toward a
  shared answer can meet this second condition. Report the intersection
  as well as the two counts, mean J, mean S and mean crossed loss.
  For questions with two answer orders, require the event under both
  orders and average the scores within layout first. Retain all
  questions, including ties and invalid continuations. Report every
  arm. This measures the geometry of the first-token predictions.
- For the signed intervention compute the interaction
  S(role) − S(role_selector) − S(role_tail) + S(base). Also count
  layouts where only the combined change meets both conditions, with
  neither part meeting both across orders. These signs describe
  non-additivity at the output. They cannot establish nonlinear
  interaction at a particular layer.
- Compare free naming to the mapped self, part, action and inverse
  other questions, the two fixed names, arithmetic, ability and the
  code opening. Switching toward a naturally incorrect answer can
  increase S. Keep actual correctness, exact continuations and the
  original 16-layout decision separate. No significance claims.
