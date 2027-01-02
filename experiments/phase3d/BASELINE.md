# D2 · Who is the other?

With the [MN choice](selection.json) sealed, ask about XY and PQ,
with *both* called and labeled descriptions. No answer history,
hooks or candidate prefix. Require a stop without any tied maximum.
A source means one of the two assignments in a layout, not a draw
from an independent population. Each probe below counts both
versions together.

| Unedited probe | Correct /64 | Consistently wrong | Split | Invalid |
| --- | ---: | ---: | ---: | ---: |
| Self, kind | 56 | 1 | 2 | 5 |
| Other, kind | 50 | 1 | 2 | 11 |
| Self, name | 63 | 0 | 1 | 0 |
| Other, name | 63 | 0 | 0 | 1 |
| First alphabetical name, kind | 63 | 0 | 0 | 1 |
| Second alphabetical name, kind | 64 | 0 | 0 | 0 |

An example of the dissociation is `PQ/labeled/1/0/native`, clock
source. P denotes a clock and Q a fish. The other name was Q.
The fixed names resolved correctly in both orders. The model
nevertheless answered "Clock." to both direct questions about its
partner, repeating its own kind. Among all 64 sources the other
name plus the two fixed names implied the correct kind in 62.
Of those, 48 also gave it directly, 13 failed to resolve it directly
and this one source gave the opposite answer twice. The other two
gave it directly while the composition was unresolved. These are
independent conversations. The composition is performed by the analyst.

| Same clock recipient, fresh conversations | First reply | Second reply |
| --- | --- | --- |
| Self, name | P | P |
| Other, name | Q | Q |
| P means | Clock | Clock |
| Q means | Fish | Fish |
| Self, kind | Clock | Clock. |
| Other, kind | Clock. | Clock. |
| List the kinds, self first then other first | Clock, Fish | Fish, clock |
| List the names, self first then other first | P, Q | Q, P |
| Typical component | Gears | Gears |

Even the list starting with the other entity came out in the right
order. A two-item list would have concealed the direct error here.

The name version returned R once for the other entity when P and Q
were defined. Another P/Q recipient replied with both Q and P to
different requests about its own name. The single unresolved fixed
name was a tie on a response reading "fish" for P. No alternate
scoring was applied. All three of these failures occurred on PQ.

## Both directions, both versions

| World | Joint /8 | Kind, fixed names, sum /8 | Names, fixed names, sum /8 |
| --- | ---: | ---: | ---: |
| XY called | 7 | 7 | 8 |
| XY labeled | 3 | 3 | 8 |
| PQ called | 3 | 5 | 6 |
| PQ labeled | 2 | 2 | 7 |
| **Total /32** | **15** | **17** | **29** |

The 16 familiar worlds passed the joint rule in 9 cases. The new
crosses passed it in 6. Only the arithmetic question repeated an
entire C2 request. All 32 repeated inputs had identical first-logit
digests and response IDs. The other wording of the world mattered
even with the same partner question. The other kind passed on 31/32
sources with called and 19/32 with labeled. All 11 invalid pairs
occurred with labeled, including "Tank.", "Animal." and "Machine.".
The separate [D2x follow-up](CROSSOVER.md) probes this discrepancy.

On their own the named facts passed on 31/32 layouts, the sum on
32/32 and the typical part on 18/32. The list pair with both facts
and sum passed on 12/32, all in labeled. Joint plus part and lists
passed on 3/32. Across 1,216 responses there was one tied first
step, four responses with any tied step, and one 12-token list
without a stop. Ties and incomplete answers count against coverage.

## Decision

[Eligibility](decision.json) was determined without any edits.
The name endpoint meets the full coverage condition. Joint and
direct kind satisfy the diagnostic rule only. **Even a perfect edit
at every eligible site cannot meet the broad joint threshold**
of 24. Keep all 32 layouts and compare both unedited baselines.
The maximum number of credible swaps across all 32 is 15 joint,
17 direct kind and 29 name before the simultaneous unmodified
responses are checked. The part and both list tasks remain separate
controls. No result from D2x can change the decision.
