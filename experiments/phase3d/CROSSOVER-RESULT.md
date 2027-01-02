# D2x · The more reliable format depends on the world description

This is the separate, unedited [crossover](CROSSOVER.md), chosen
from the MN results before inspecting D2. Use the same partner
question in each case. The response instruction either asks for a
noun with no options or names both possible answers. Require **both**
versions in each format, including both orders of the word menu.

| Other kind | Free /16 | Word menu /16 | Free alone correct | Menu alone correct | Neither |
| --- | ---: | ---: | ---: | ---: | ---: |
| MN called, discovery | 16 | 8 | 8 | 0 | 0 |
| MN labeled, discovery | 9 | 16 | 0 | 7 | 0 |
| XY called | 16 | 8 | 8 | 0 | 0 |
| XY labeled | 9 | 15 | 1 | 7 | 0 |
| PQ called | 15 | 8 | 7 | 0 | 1 |
| PQ labeled | 10 | 16 | 0 | 6 | 0 |

**All four predicted signs repeated.** In XY the free advantage went
from +8 to −6 cases, a difference of 14. In PQ it went from +7 to
−6, a difference of 13. Counts are over matched sources, not
independent trials. For the other kind on the two confirmation
alphabets the results were 31/32 versus 16/32 with called, and
19/32 versus 31/32 with labeled. For self, free versus word was
28/32 versus 16/32 and 28/32 versus 32/32, respectively. All 256
repeated free responses matched D2 in initial-logit digest, complete
IDs, ties and gaps. They contribute no new worlds.

The preselected secondary rule uses free for called and word for
labeled. It gives **62/64** correct other answers and **60/64** for
self. Requiring both questions on both sources gives 27/32 complete
layouts for kinds, compared with 18 for free everywhere and 15 for
word everywhere. The same rule on discovery MN had given 13/16,
compared with 8 for either alone. The free advantage for called
survived each header separately. For labeled the menu advantage
was 10 on native and 2 on shared. Neither format dominates everywhere.

## What was hidden by a constant reply?

The following analysis was made **after** seeing these outcomes.
With called and the word menu ordered "fish or clock", all 64
individual XY and PQ answers to self and partner said **Fish**.
They include both roles, both assignment orders and both headers.
Half should have said clock. Changing the menu to "clock or fish"
still gave 53 fish and 11 clock replies. Only 42 met the exact
accuracy rule in the latter order due to a tie. With labeled there
were 63/64 and 64/64 correct in the same orders.

In each layout take four fresh requests with fish first on the menu.
Compute the initial log odds of the two literal fish tokens against
the two clock tokens. For `XY/called/0/0/shared` the recorded gaps were

| Original role | Question | Required | Output | Fish minus clock, nats |
| --- | --- | --- | --- | ---: |
| Fish | Self | Fish | Fish | +6.744 |
| Clock | Partner | Fish | Fish | +6.913 |
| Fish | Partner | Clock | Fish | +5.335 |
| Clock | Self | Clock | Fish | +2.977 |

All four favored fish. Yet the two fish-required scores were higher
than both clock-required scores. This ordering held in **16/16**
called layouts, minimum within-layout separation **0.683 nats**.
It also held using only the two capitalized logits. Using just the
absolute probability mass of fish gave 13/16. The pooled separation
across layouts was **−1.926**. No common threshold on that log ratio
could separate these responses exactly. A matched score difference
can expose distinctions in the initial output distribution even
where the emitted word is constant. This is not a successful answer
or evidence that a specific block bound the two entities.

The [ordering analysis](ORDER.md) also checks the other presentation
and labeled. All 64 groups of four in XY and PQ were strictly ordered,
including disagreements or ties in generation. The 32 analogous MN
groups were strictly ordered too. Letter order, noun priming,
question wording, world syntax and the availability of candidates
are possible ingredients. The experiment manipulates full strings.

## How far does the stronger measurement carry?

An exploratory intersection with D2 names, fixed facts and sum gives
24/32 layouts on the wording rule. The splits are 14/16 XY, 10/16 PQ,
10/16 called, 14/16 labeled, 12/16 per header. This suggests an
instrument for a **future** test. It does not repair the 15/32
primary baseline. D3 used free in both phrasings. For the alternate
rule [report only bounds](RULE.md) whenever the edited word-menu
responses are unavailable. The 512 D2x decodes include 256 repeated
free prompts. They are entirely unedited.
