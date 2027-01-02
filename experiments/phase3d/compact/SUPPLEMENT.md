# D4a · Does the role exchange survive a more reliable measurement?

**22 of 32 layouts passed at 4–31.** Of the 24 that were jointly
correct before intervention, only two failed after the exchange.
The original [D3 result](../RESULT.md) of 13/32 on the fixed free
questions stands. All 13 successes survived. The nine new successes
are exactly the nine layouts newly measurable in the [unedited
comparison](../OTHER.md). This result hits the [prior upper bound](../RULE.md)
for this restricted exchange, but still misses the original 24/32
criterion and its P/Q and called slices.

## Which answers are new?

D4a supplied two counterbalanced word menus on each of the self and
partner kind questions in 16 labeled layouts. Every other answer
in this supplement was previously observed in D3. The four kinds of
control questions (two self/other names and two fixed facts) and
the sum were unchanged. We asked for the two names and the two
kinds in separate reset conversations. Eligibility uses D2 and D2x
plus the simultaneous base for each edited question. We require
both recipients, all versions, both fixed name lookups and the sum.

64 prompt pairs × 2 sources × 12 arms gave 1,536 D4a responses.
Of the 12 arms, 10 have matching D3 questions. The two shorter arms
are reserved for the fresh panel. D4a used 24 replies per batch
and D3 used 80. All 128 natural comparisons against D2x matched
initial logit digests, output IDs, ties and gaps. All sham and full
reconstructions matched too, 128/128 each. All 64 pre-question
contrast hashes matched all 19 D3 records of their respective
layouts. Two answers had initial ties. None hit the length cap.

## Results

The interval column is the bound calculated from the D3 and
unedited records alone. It is not a statistical confidence interval.
All counts retain the original 32 layouts. Parentheses give the
number eligible by endpoint.

| Exchange | Earlier possible joint range | Observed joint (24) | Kind (26) | Name (29) |
| --- | ---: | ---: | ---: | ---: |
| Base or sham | 0–0 | 0 | 0 | 0 |
| Full reconstruction | 10–24 | 24 | 26 | 29 |
| 4–7 | 0–0 | 0 | 0 | 0 |
| 8–11 | 0–0 | 0 | 1 | 0 |
| 12–15 | 0–1 | 0 | 0 | 2 |
| 16–31 | 0–0 | 0 | 0 | 0 |
| 12–31 | 0–13 | 0 | 0 | 20 |
| 8–31 | 8–22 | 21 | 23 | 28 |
| 4–31 | 8–22 | 22 | 24 | 29 |

- The 4–31 hits were 13 X/Y and 9 P/Q, 8 called and 14 labeled,
  12 native and 10 shared. Both failures among the 24 eligible
  layouts were the original called failures. In all 22 hits, all
  eight fixed questions retained a positive initial gap for the
  correct kind. Sixteen passed the [exact-token check](../UNCHANGED.md).
  No hit retained the entire control set's initial logit digests.
- The 8–31 exchange retained 11 prior successes and gained ten.
  All nine newly eligible layouts passed, plus one formerly
  eligible miss. The remaining labeled miss in
  `XY/labeled/1/0/shared` produced Clock and clock for the shifted
  self, but with a tie in the clock-first order. Adding 4–7 to
  8–31 gained two and lost one, with 20 shared hits and one shared
  miss. Adding 8–11 to 12–31 gained 21 and lost none.
- Among the 53 eligible directed sources after removing the
  discovery layout, five showed a pure name switch at 12–31
  followed by a joint switch at 8–31. One of the five also showed
  the kind-only switch at 8–11. This is the same D3 case whose free
  kind answers were reused. Neither pattern recurred on both
  recipients of the same layout (0/23 eligible).
- For the four preselected [Tank cases](../TANK.md), both menu orders
  gave Fish for the clock's original partner under no intervention.
  Under 4–31, three layouts passed the joint matched test. The fourth,
  `XY/labeled/0/1/native`, failed unedited in the reverse direction
  and remains excluded. A changed answer format avoids the observed
  surface error on these requests. It does not explain that error.

The supplement shares data with D3. It cannot provide an independent
replication. Its raw questions and case-level gates are in
`d4a/`, `supplement/` and `unchanged/` in the archived tables.
