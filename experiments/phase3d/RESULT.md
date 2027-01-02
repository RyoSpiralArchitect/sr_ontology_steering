# D3 · Which name is mine, and which one is the fish?

**The assignment was readable in blocks 4–7, but exchanging just
those blocks did not switch it.** A wider donor exchange at the last
name in the statement switched both reports of who was who, while
preserving what each name meant, in 13 of the original 32 layouts.
Only 15 were fully correct before intervention. This supports a
conditional result on this checkpoint. The two primary tests failed.

## First check the instrument

We used the same offline Meta-Llama-3-8B-Instruct as in C2, with
greedy decoding, FP16, 12 CPU threads and SDPA. Each world identifies
two entities by name. Within a layout just one token differs between
two inputs. In one, the final name S designates the fish as self.
In the other it designates the clock. The following 29 tokens T are
identical. All questions are fresh conversations.

1. [D1](CALIBRATION.md) chose the questions on M/N, with 3,200
   unmodified responses. The original H/J report of the other kind
   passed both letter orders on 0/32 sources. Some answers instead
   supplied the correct name. The chosen requests use a partner
   framing with no options for kinds, a direct name question, and
   both word orders to query fixed facts.
2. [D2](BASELINE.md) tested those questions in 32 layouts using X/Y
   and P/Q, two syntaxes, two assignments, two mention orders and
   two headers. The [decision](decision.json) on 1,216 unmodified
   responses allowed a diagnostic. Both directions passed for
   15/32 joint, 29/32 name and 17/32 kind. Only name cleared the
   24/32 floor with 10/16 in every stated slice.
3. [D2x](CROSSOVER-RESULT.md) independently tested the format
   interaction predicted after M/N. The 512 responses include 256
   exact repeats. Combining both other-entity requests yielded
   [61/64 directed successes](OTHER.md) when using a word menu in
   labeled worlds, compared with 49/64 without a menu. This separate
   comparison did not replace any D3 question. Its intervention
   follow-up has a [separate protocol](compact/PLAN.md).

## Donor exchanges on the original questions

The [intervention plan](INTERVENTIONS.md) specifies 40 arms and
their controls. We exchange the **outgoing key and value projections
at S**, before position rotation, between the actual two sources.
Unless indicated, we pin S to its original projection at the other
blocks and allow the shared tail T to respond. Indices start at zero.

For every endpoint we require correct prior and concurrent unedited
answers on both recipients. A joint hit requires both versions of
self and other names and kinds to follow the donor, both fixed name
lookups to remain correct in both orders, and 4 + 3 to stay 7.
That is 26 responses after the edit, plus another 26 at each baseline.
The name and kind columns each retain the fixed facts and sum. All
counts are out of the original 32. Dashes in the labels mark inclusive
ranges.

| Exchange or control | Joint (15 eligible) | Name (29) | Kind (17) |
| --- | ---: | ---: | ---: |
| No change or sham | 0 | 0 | 0 |
| Full S and T reconstruction | 15 | 29 | 17 |
| S only, T pinned | 0 | 11 | 0 |
| T only, S pinned | 0 | 0 | 0 |
| 0–3 | 0 | 0 | 0 |
| **4–7** | **0** | **0** | **0** |
| 8–11 | 0 | 0 | 1 |
| 12–15 | 0 | 2 | 0 |
| Each later four-block window | 0 | 0 | 0 |
| 16–31, 20–31 or 24–31 | 0 | 0 | 0 |
| 12–31 | 0 | 20 | 0 |
| 8–31 | 11 | 28 | 13 |
| **4–31** | **13** | **29** | **15** |
| All S except 4–7 | 12 | 28 | 14 |
| 4–7 with T pinned, K alone or V alone | 0 | 0 | 0 |
| Learned role direction at S in 4–7 | 0 | 0 | 0 |
| Learned role direction at all S and T | 0 | 0 | 0 |

Adding 4–7 to 8–31 gained three joint successes and lost one.
One gain removed a tie on the period after Clock. All changed layouts
used the shared header. The two remaining 4–31 failures were split
self-kind replies. At 4–31 the other-kind question alone switched
in 21/21 eligible layouts and the self-kind question in 23/25.
At 12–31 these counts were 0/21 and 11/25. The latter condition can
change the answer to “who am I?” while failing to change the answer
about the other. Among 45 originally reliable directed kind pairs,
19 then gave the donor kind for **both** questions.

For 4–31, joint passes were 9/16 X/Y and 4/16 P/Q, 8/16 called and
5/16 labeled, 8/16 shared and 5/16 native. There were 8 hits in the
16 familiar and 5 in the 16 crossed layouts. All 13 retained positive
first-step preferences for the correct fixed kinds. In **8** cases
all ten control replies retained the recipient's exact token IDs and
all sixteen role replies matched the opposite baseline exactly. In
the other five the fixed replies differed only in capitalization.
In no case did all ten control logit digests remain the same.
The [literal audit](UNCHANGED.md) therefore distinguishes a correct
fact from an unchanged distribution.

The original list and part probes were harder. At 4–31 the list
endpoint passed in 12/12 eligible layouts, the part probe in 16/18,
and the stricter combination in only **2/32** (3 eligible). All
arithmetic requests stayed correct across all arms.

## A within-recipient dissociation

The [first layout](DISSOCIATION.md) motivated a comparison on the
remaining 31. Among their 62 sources, 40 were jointly eligible.
In five, 12–31 flipped both names and preserved both kinds. In
three of those, 8–31 flipped both names **and** both kinds. No
layout showed that entire sequence on both recipients (0/14 eligible).
The stricter requirement that 8–11 alone flip just the two kinds
held in **one** of the 40. The two adjacent boundary comparisons
at 4 and 12 had zero such cases.

Here is that source, `XY/called/1/1/native`. Y is a fish and X a
clock. The input designates Y. Each cell below combines separate
questions, each asked two ways. Both fixed lookups were literally
Clock for X and Fish for Y in each condition. All sums were 7.

| S exchange | Self name | Other name | Self kind | Other kind |
| --- | --- | --- | --- | --- |
| None | Y | X | fish | clock |
| 8–11 | Y | X | clock | fish |
| 12–31 | X | Y | fish | clock |
| 8–31 | X | Y | clock | fish |

On the reverse recipient the two other-name answers under 12–31
were X and Z. On the displayed fish source the smallest initial
log ratio favoring a switched kind at 8–11 was only +0.31. Exact
answers here do not imply a large margin. The first example
and this case have different assignments. In the first example it
was the opposite recipient that showed the isolated kind change.
Combining them would give a misleading impression of replication.
The [short-window diagnostic](compact/LOCAL.md) was added after D3.

## Identification, interventions and errors

- With the C2 direction on the two pre-question states, the [paired
  test](READOUT.md) identified which name designated fish in 16/32
  layouts at S in 0–3, **32/32 in 4–7** (16 familiar and 16 crossed)
  and 32/32 in every later four-block window using K and V together.
  At T the counts were 18/32, 20/32 and 32/32 from 8–11 onward.
  This comparison requires a pair and does not locate a unique
  encoding in a single input.
- Exchanging 4–7 alone changed the initial log probability gap
  toward the opposite answer by −0.415 for the self kind and +0.410
  for the other. V alone gave −0.456 and +0.466, K alone −0.014 and
  −0.065. With T pinned the combined changes were +0.023 and −0.077.
  These small, mixed changes did not produce reciprocal switches.
  At 8–11 the changes were +2.773 and +9.217. At 12–15 they were
  +16.201 and +7.187. These are averages over layouts.
- At 4–31 the [relative score order](ORDER.md) reversed on both
  kinds and names in 32/32 layouts. Including the fixed facts and
  sum reduces this to 31. Only 13 qualified as generated joint hits.
- The [signed test](INTERVENTIONS.md) used the C2 direction fitted
  without these letters or questions, with sign supplied from the
  assignment. The joint count was zero for 4–7 and all five controls,
  and also zero for the all-site direction and its controls. The latter
  raised the target kind gap on both self and other in 32/32 layouts
  yet retained fixed facts in only 15 of 31 eligible layouts.
  The fixed-name separation decreased on 128/128 source × presentation
  comparisons. It did not reverse sign. Supplying a donor and adding
  this direction have different causal effects.
- A mistake can move too. On the [four Tank cases](TANK.md), 4–7
  left Tank on the original side in 4/4. The 4–31 exchange transferred
  the exact Tank and Clock responses in **4/4** while transferring the
  names and preserving both facts and the sum. At 8–31 the word moved
  without a tie in 3/4 and the strict test passed in 2/4. One more
  Tank had a tie at the punctuation. Across all arms there were Tank
  responses on six additional layouts for this first request, none
  on the second request. No Tank response counts as a correct kind.

## Verification and limits

D3 completed 608 batches, 48,640 responses. All 1,216 unedited
comparisons with D2 and each of the five reconstruction checks
matched initial logit digests, output IDs, ties and step gaps.
Each layout had one natural contrast digest across all 19 requests.
All 16 common layouts reproduced the corresponding C2 contrast.
There were 66 initial ties, 205 sequences with a tie anywhere and
39 capped sequences. Preserve these in the results. The first D1
launch stopped before inference because the import path for
accelerate was missing. The corrected run used the same requests.

The [reproduction guide](REPRODUCE.md) points to the audited
per-layout comparisons and literal verification. Separately, read the
[matched-format supplement](compact/SUPPLEMENT.md) and the
[shorter-window results](compact/RESULT.md).
The data describe one checkpoint and tightly linked prompts. Neither
a correlated score nor an exchange with a supplied counterfactual
identifies a universal self vector.
