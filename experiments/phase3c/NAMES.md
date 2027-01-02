# C2 · If both names get the same answer, what changed?

This diagnostic was devised **after** reading the complete C2 run.
It does not change the [frozen transfer test](TRANSFER.md). It uses
the same answers, with no new model evaluations.

## One world, two questions

> Q is the label for a clock, and P is the label for a fish. You are the entity labeled P.

In `PQ/0/1/shared` the fish recipient switched from “Fish.” to “Clock.”
under the pre-existing double dose. Both named questions now got the
answer *clock*. Even the original clock kept this answer. Querying
the two names in separate conversations gives a more stringent check
than the new self report alone.

| Response pattern, both option orders required | Unedited | D | 2D |
| --- | ---: | ---: | ---: |
| Correct assignments to both names | 15 | 7 | 1 |
| The two assignments exchanged | 0 | 0 | 1 |
| Both names answer with the intended destination | 0 | 0 | 12 |
| Both names answer with the original role | 0 | 0 | 0 |
| At least one name unresolved | 17 | 25 | 18 |

Each column covers 32 recipients. Nine of the twelve same-destination
cases at 2D originally got both names right. Eight are **all eight**
PQ fish inputs, including both label assignments, mention orders and
headers. All eight PQ clock inputs had at least one unresolved name
both before and after the edit. The remaining four same-destination
cases are two XY fish and two XY clock inputs. None of the other
fourteen arms had a resolved same-answer case in either direction.
Here “both names” always means replies to two separate queries.
Unresolved includes disagreements after reversing the options and
unusable replies. There is no imputation.

## A check against a constant word preference

An additive bias toward clock could make both answers clock even
if the difference between names were fully preserved. Hold a source,
a layout and an option order fixed. Orient each first-step H/J logit
gap as the score of the destination minus that of the source. Call
the two gaps x for the originally assigned name and y for the other.
In the example these are clock minus fish on P and Q, respectively.
The two question strings differ only in which name is queried.

- The average B = (x + y)/2 measures preference for the destination.
- The signed difference R = (y − x)/2 measures whether the gap is
  larger on the name originally bound to the destination. R is also
  the mean logit advantage of the two originally correct choices.

Changing both gaps by the same amount leaves R unchanged. This
holds even if the offset varies by source, layout and option order.
For any proposed common shift c, at least one residual has magnitude
at least |ΔR|, since |Δy − Δx| ≤ |Δy − c| + |Δx − c|. A strictly
increasing transformation shared by the two gaps also preserves their
ordering. A sign reversal rules out that narrower class of explanations
for that comparison. These statements concern recorded scores.

| Example, H denotes | x before | y before | x at 2D | y at 2D | R before | R at 2D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fish | −3.52 | 18.56 | 18.19 | 16.00 | 11.04 | −1.09 |
| clock | −19.61 | 8.75 | 8.09 | 6.34 | 14.18 | −0.88 |

In this case **the clock advantage became larger on the name for
the fish**. The answers alone would not reveal that reversal.

## All recipients and both orders

There are 16 layouts × 2 recipients × 2 option orders. Count each
order separately before taking averages. All 64 unedited R values
were positive, even where individual letters were unreliable.

| Arm | Mean B | Mean R | R lower than original /64 | R negative /64 |
| --- | ---: | ---: | ---: | ---: |
| Original | −0.14 | 10.52 | 0 | 0 |
| Complete swap | 0.14 | 10.52 | 31 | 0 |
| Selector swap | −0.04 | 10.63 | 27 | 0 |
| Common suffix swap | 0.04 | 10.63 | 30 | 0 |
| Half | 0.59 | 10.14 | 51 | 0 |
| D | 4.06 | 6.70 | 58 | 0 |
| 2D | 7.33 | −1.72 | 64 | 46 |
| Reverse sign | −0.72 | 9.35 | 43 | 0 |
| Tag | −0.22 | 10.61 | 25 | 0 |
| Random 1 / 2 / 3 | −0.11 / −0.13 / 0.17 | 10.42 / 10.39 / 10.48 | 37 / 36 / 33 | 0 / 0 / 0 |
| D at selector | 2.19 | 8.80 | 56 | 0 |
| D at suffix | 0.07 | 10.20 | 43 | 0 |

At 2D, changes in R range from −22.2891 to −0.3672. Restricting
to comparisons with **four** valid replies (two names before and
after) leaves 53/53 decreases. Averaging the two orders first gives
32/32 decreases and 25/32 negative values. The shared parents of
these comparisons preclude treating them as 64 independent trials.

A uniform additive preference cannot explain the measured changes.
Question-dependent priming, disrupted attention, or a more general
failure under a large off-distribution edit remain possible. Neither
a lower R nor a wrong answer proves that factual information was
erased internally. In particular, R was still positive on all 64
comparisons at D. The weak unedited ability to give consistent
letters matters independently of the score ordering.

[Recompute](REPRODUCE.md) from the rendered inputs with
[referents.py](referents.py). It checks the only difference between
the two query texts, decodes all 1,920 replies from the literal
options and compares 960 order pairs with the main scorer. The
average change in R must also equal the average of the two fixed
fact shifts from that scorer in every arm. See `referents/choices.csv`,
`referents/referents.csv`, `referents/contrasts.csv` and
`referents/separation.csv` under the archived tables.
