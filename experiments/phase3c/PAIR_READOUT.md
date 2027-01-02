# Which of these two prefixes assigns the fish?

This is a supplementary localization test, defined during the C2 run
after inspecting the first two layouts (XY/0/0, both frames), the
training energy and the pooled leave-one-family-out cosine. The question
arose because the clock sometimes replied “Person”. A decoder may
contain information it fails to use for a particular request.

## Task

For a fixed description with both names, take the two prefixes ending
before the question. One selects tag zero, the other tag one. Score the
two by the same linear functional on their unedited keys and values.
Choose the higher score as the fish assignment. A two-way comparison
requires no fitted intercept. A score difference is enough. Never use
the downstream answers to fit, orient or choose a direction, readout
window or threshold.

The direction D is the balanced fish-minus-clock mean from the transfer
experiment. The archive orders each pair by role. Multiply the stored
difference or dot product by −1 when tag one denotes fish to put the
inputs in *tag* order before applying the decision. Decode tag zero
on a positive difference and tag one on a negative difference. Only
then check the mapping. The two orientations of each pair give opposite
predictions. They constitute one observation.

## Measurements

- On the 16 training pairs hold out one entire wording and alphabet
  at a time. Use the other three families, twelve contrasts, to
  reconstruct the mean in double precision for this check. This tests
  the orientation of individual pairs, which an average cosine can hide.
- For the 16 evaluation pairs use the actual FP32 mean over all 16
  training pairs and the dot products recorded by the runner. Demand
  agreement across all 17 question contexts of each layout. Report
  zero, undefined and inconsistent signs as undecided, keeping the
  denominator fixed. Also show the number of predictions correct with
  every signed cosine above 0.00001 as a sensitivity check. It is not
  a bound on roundoff.
- Use the whole 32-block cut and each fixed group of four adjacent
  blocks, starting at zero. For each, report keys alone, values alone
  and both projections. Use the selector, the 29 common following
  positions, and both together. The same slice of D applies to both
  inputs. Pooling is by concatenation before taking the dot product.
  Compute signed cosines with positive sign for fish. Include the
  counts choosing the first tag and the first mention. Both nuisance
  strategies alone get eight correct if used on the entire grid.
- Report all windows. Do not select one for a new intervention. These
  measurements describe paired discriminability at the cut. They do
  not classify an isolated prefix, identify an entity absent from
  training, or show that the model uses that information. The two
  held-out formats share entities and the exact fixed suffix. C3's
  single noun has a different context, position and intervention.

Use this alongside the generated responses, the original
[transfer decision](TRANSFER.md) and [distribution comparison](DISTRIBUTIONS.md).
No extra inference or changes to the decision rules.
