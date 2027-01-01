# D4 · Can we leave the final sixteen selector blocks untouched?

**Yes, in a subset.** Exchanging S in 8–15 alone moved both reported
names and kinds while preserving the two fixed facts and sum in
17/32 layouts. With 4–15 it was 18/32. In the 31 layouts after
the original discovery case the counts were identical, with gains
and losses on different inputs. Neither window met the broad criterion.

## Which questions and which comparisons?

The [protocol](PLAN.md) follows the unedited [format comparison](../OTHER.md)
and one D3 example. It uses free partner questions in called worlds
and two word orders in labeled worlds. The 64 batches of D4a query
the labeled kinds. D4b contributes another 352 batches, the called
kinds plus all names, fixed facts and arithmetic. Both use the same
two recipients and references. In a restricted exchange only S in
the named blocks takes the opposite key and value. Other S projections
stay original. The shared 29-token continuation T responds freely.

The fresh comparison uses only D4 for edited replies. Its 416 batches
supply 832 inputs × 5 arms = 4,160 replies. D4a also has seven longer
or isolated masks on its own 128 inputs. These supply 896 additional
replies for the [supplement](SUPPLEMENT.md). Thus D4 has 5,056
decodes, with sharing between the tables. The supplement uses earlier
D3 results for unchanged questions. The two tables share worlds and
controls and cannot be summed as independent replications.

## Both sources must pass in the same world

Prior (D2 and D2x) and concurrent unedited responses must pass first.
Each joint hit then requires all 26 edited replies to pass on that
layout. Counts retain the full panel of 32. In the table, names and
kinds each include the fixed lookups and arithmetic.

| Window | Joint (24 eligible) | Name (29) | Kind (26) | Called (10) | Labeled (14) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8–15 | 17 | 21 | 22 | 3 | 14 |
| 4–15 | 18 | 23 | 21 | 5 | 13 |
| 8–31, supplement | 21 | 28 | 23 | 8 | 13 |
| 4–31, supplement | 22 | 29 | 24 | 8 | 14 |
| Full S and T reconstruction | 24 | 29 | 26 | 10 | 14 |

- Adding 4–7 to 8–15 gained three and lost two. Fifteen passed
  both, four neither. The pilot was a gain. The other 23 eligible
  layouts gave **17 each**, with two gains and two losses.
  For 8–15, hits were 10 X/Y, 7 P/Q, 9 native and 8 shared.
  For 4–15 they were 10, 8, 11 and 7. Format and syntax covary.
  The called/labeled split cannot isolate either effect here.
- Adding 16–31 to 8–15 gained five and lost one joint hit, with
  16 shared hits and two common misses. The name endpoint gained
  seven and lost none. These are paired cross-panel comparisons.
  An extra block range need not improve every output.
- All eight fixed lookups and both sums retained exact recipient
  IDs in nine of the 17 hits at 8–15. In eight of those, the 16
  role replies also matched the donor's IDs. At 4–15 the respective
  counts were 13 and 13. No joint hit preserved all initial control
  digests. Correct fixed-kind preferences stayed positive in all hits.

### What changed when 4–7 was added?

| Layout | Result | Relevant source and reason |
| --- | --- | --- |
| PQ/called/0/1/native | Gain | Clock, both other-name versions now agree |
| PQ/called/1/0/native | Gain | Fish, both other-name versions now agree |
| XY/called/0/0/shared | Gain | Pilot fish, self kind and other name now pass |
| XY/called/0/1/shared | Loss | Fish, self kind split between Clock. and Fish. |
| PQ/labeled/1/1/shared | Loss | Clock, fixed P printed clock with an initial case tie |

The last row first appeared to be a broken fixed fact. **The emitted
word was correct.** The top two tokens clock and Clock both had
probability 0.499937. The original rule disqualifies a tie at any step.
The [post-hoc printed-word audit](../printed.py) inspected every fixed
reply in D3 and D4b. For both short exchanges the correct word was
printed in all 256 requests, including layouts ineligible for a role
test. There were 256/256 tie-free at 8–15 and 254/256 at 4–15. The
other case tie at 4–15 was fish and Fish in XY/called/1/1/shared.
It also had a separate name failure. No scores were revised.

## Two windows, one source

D3 supplied one full pattern with the wider late exchange. Before
reading D4 responses we [specified](LOCAL.md) the corresponding
shorter comparison. The singled-out fish Y in
`XY/called/1/1/native` met the prediction. Every entry combines
separate requests. X was always Clock and Y was always Fish when
asked directly. Arithmetic was always 7.

| Exchanged S | Name of self | Kind of self | Name of other | Kind of other |
| --- | --- | --- | --- | --- |
| None | Y | fish | X | clock |
| 8–11 | Y | clock | X | fish |
| 12–15 | X | fish | Y | clock |
| 8–15 | X | clock | Y | fish |

The case was **selected in D3**. The first three rows use D3 and
only the union is a new D4 intervention here. The other 30 layouts
outside both discoveries gave zero full patterns on 51 eligible
sources. Across all layouts it was 1/55 eligible (1/64 total) and
0/24 reciprocal (0/32 total). At 8–15 the reverse recipient gave
Y twice for self name and Y twice for other name. The correct
reverse other name is X. At 4–15 the two other-name replies split
between X and Y. The input pair passes the full reciprocal test
at 8–31, and also at 4–31.

### The error is reproduced by combining the answers too

After reading both panels we checked a stronger equality of output
IDs, **without requiring correctness**. For each of four kind
requests require the answer at 8–11 to equal that at 8–15, and
12–15 to equal base. For the four name requests reverse the roles of
the two small windows. All five controls must be identical across
the four arms. Retain stops and reject ties.

Only the two recipients of the displayed layout met the full token
equality, out of 64. Both had changes in each question family. On
the fish side all eight role answers changed. On the clock side
all four kinds changed but only the two self-name answers changed.
The wrong other name already produced by the isolated 12–15
exchange reappeared at 8–15. No initial logit digests satisfied the
same entire pattern. The equality describes a few emitted strings,
not a decomposition of hidden states or probability distributions.
See [composition.py](composition.py) and the archived
`composition/checks.csv` for all 832 requests.

## Technical record

D4b reproduced all 704 D2 answers and all 704 D3 references in each
of base, sham and full exchange, including initial logit digests,
tokens, ties and gaps. Its within-batch controls matched in all
704 comparisons each. All 352 pre-question contrast digests matched
every D3 question for the corresponding layout. There were five
initial ties, ten replies with any tie and no capped replies. D4a
has [its own record](SUPPLEMENT.md). All 64 sources passed the
technical comparison across batch sizes. The fresh shorter panel
is still an exploratory follow-up. It measures changes of answers
on a supplied donor pair, with no transfer claim for a learned vector.
