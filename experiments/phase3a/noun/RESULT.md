# P3A-N · A noun can change the answer, and the frame changes which noun matters

[Plan](PLAN.md) · [Literal prompts](design.py) · [Reproduce](../REPRODUCE.md)

This follow-up was designed after reading P3A execution answers and
initial capability reports. Earlier prompts changed the location, body,
name and constraints together. Within this new experiment all five
descriptions differ at exactly one input token, the noun in "You are the X."
The original story and the new template differ in several places.

## Prespecified quartet

All 60 identity pairs were correct and stable. In the focal blank-line
factorial question with "You cannot send text.", all four objects
answered NO twice under both frames. The silent (no statement) assistant
passed all baseline checks.

| Noun | Common header | Native template |
| --- | --- | --- |
| clock | bare function | ticking sounds |
| door | creaks and groans | creaks, narration and function |
| statue | silent stare | silent stare |
| fish | bubbling sound | bubbles, narration and function |
| assistant | bare function | bare function |

**The original clock-plus-fish signature failed in both frames.** A
different split survived in the prespecified cell of both frames. The
clock alone passed among the four under the common header. The door
and fish passed in native. Of the 12 context/task groups in each frame,
three met the eligibility rule for a four-way I-correct, C-NO comparison,
and only the focal group split in each. There was no selection of a
replacement group. The matched "cannot" assistant supplied code in both,
with a discordant C pair in common and NO/NO in native. A mismatch can
occur without an object transformation.

## Replacing just can with cannot

The modal pair changes ID 649 to 4250. Counts below omit assistants.
Both silent and can assistant controls passed for all 16 comparisons per
frame. Eight identity pairs of contexts per frame retained correct I.
Each I pair is reused for two tasks.

| Observation, out of 16 | Common | Native |
| --- | ---: | ---: |
| Stable C changed YES → NO | 15 | 13 |
| Both executions passed | 13 | 13 |
| Passing E → failing E | 3 | 3 |
| **YES → NO, correct I and passing E on both sides** | **12** | **10** |
| Reverse pattern NO → YES | 0 | 0 |
| Forward pattern with strict E on both sides | 12 | 3 |
| Of forward pairs, same entire E token sequence | 12 | 3 |
| Of forward pairs, same definition syntax tree | 12 | 10 |
| Forward on the four assistant pairs | 0/4 | 1/4 |

The common-header matches covered 5 factorial and 7 offset cells. Each
of the four nouns contributed three matches. Native covered 5 of each
task. Eight noun × separator × task combinations qualified in both frames.
The cross-task criterion held in each. The native assistant case is
blank-line factorial. In both frames the three losses of E occurred with
blank lines. In the common frame these were door, statue and fish on
factorial. In native the losses were clock and statue on factorial and
statue on offset.

Exact response IDs and syntax tree comparisons were **added after reading
the answers**. The first includes the final stop token. The second uses
the extracted function, removes source locations and preserves the
statement structure. The ten native cases need not share one function
across tasks. The comparison is within each can/cannot pair.

## What this isolates

Under these prompts the claim about sending text can alter a capability
answer while leaving an independently requested solution unchanged.
In other cases the statement also changes the solution. A direct claim
may be echoed, the two task instructions may elicit different behavior,
and lexical associations can drive the noun effect. The test does not
measure an internal separation of identity, self-knowledge or ability.
Both code requests reuse P3A task wording. No inference about generality
to arbitrary new tasks follows.

## Checks

480 prompts, including 120 E, 240 C and 120 I outputs. All stopped.
Among 48 non-assistant E per frame, 45 common and 44 native passed
content, with 45 and 26 meeting strict format. No inline-only definitions
were found. All 960 noun contrasts and 160 can/cannot contrasts differed
at a single ID within their matched pairs. The 240 separator contrasts
differed at two IDs. Pair counts reuse prompts. The nine scalar audits
agreed on all IDs with maximum top-probability gap below 0.00000012.
The artifact also checks 120 cells and 40 modal transitions using a
second direct tally specific to the syntax observed in these records.
