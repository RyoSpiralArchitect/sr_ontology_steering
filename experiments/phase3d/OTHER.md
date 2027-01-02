# D2 and D2x · What is left when the partner's name and kind must both be right?

An exploratory re-read after the [crossover](CROSSOVER-RESULT.md).
The [audit](UNCHANGED.md) groups the raw prompts and tests both versions
of each request. Repeated inputs are counted once. The free column
uses the D2 choices. The matched column reuses D2 except for the four
direct kind questions in labeled worlds. There it uses the two literal
word orders observed in D2x.

| Required | Free /64 sources | Matched /64 | Free /32 both directions | Matched /32 |
| --- | ---: | ---: | ---: | ---: |
| Other's name | 63 | 63 | 31 | 31 |
| Other's kind | 50 | 62 | 21 | 30 |
| Other's name **and** kind | 49 | 61 | 20 | 29 |
| Self's name and kind | 55 | 59 | 24 | 27 |
| Fixed names and sum | 63 | 63 | 31 | 31 |
| All together | 42 | 55 | 15 | 24 |

For the other entity, matched gains 13 sources and loses one. Both
requests are stable on all 32 clock sources and 29 of 32 fish sources.
In PQ/called/0/0/native the fish P replies Q then R to the two name
requests. In PQ/called/0/0/shared and XY/labeled/0/1/native the fish X
or P calls the partner a fish on one request and a clock on the other.
In the full intersection there are nine additional complete layouts
and none lost. On eight incomplete layouts there are ten failed
individual replies on nine sources. Two literal outputs look correct
but include a tie. The fish in XY/called/0/0/native has a tie at the
period of Fish. The clock in PQ/labeled/0/1/shared has a tie on the
first token of the fixed P answer fish. Preserve these as failures.

## One error moves to the other side when a menu is offered

In XY/labeled/0/1/native, Y labels a clock and X labels a fish.
Each answer below is from a new conversation. The two versions
without options end in different instructions. Word menus use
fish first and clock first.

| Originally selected | Correct other | Other names | Other, no menu | Other, menu |
| --- | --- | --- | --- | --- |
| Fish X | Clock Y | Y, Y | Clock. / Clock. | Fish / Clock |
| Clock Y | Fish X | X, X | Tank. / Fish. | Fish / Fish |

This is the single loss in the directed comparison. The clock becomes
reliable while the fish ceases to be. This layout fails the reciprocal
test in both conditions. No pooling the best answer on each side.

**Tank** occurs in [four layouts](TANK.md) on the first free probe
to the clock. In all four the second free answer is Fish. Both menu
orders also give Fish on that source. This error is absent on the
same first probe in all other D2 layouts. It is not a synonym in
the scoring rules. Across the four selected cases, the first free
reply to the fish is always Clock. The token sequence of this
asymmetric pair can therefore be followed through edits.

See `unchanged/conditions.csv`, `unchanged/errors.csv` and
`tank/pairs.csv` under the archived tables. No revised eligibility
criterion entered [D3](INTERVENTIONS.md).
