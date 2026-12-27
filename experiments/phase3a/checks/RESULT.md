# Follow-up validity checks

[Design fixed after P3A](PLAN.md) · [Reproduction](../REPRODUCE.md)

## 8B · Assistant identity depends on the answer options

Counts below are door selections in a neutral **assistant** prompt.
All 20 possible pairs of different door and assistant positions appear
in each column for each frame and separator. Other choices are balanced
marginally. Each row represents the same 20 permutations used four times.

| Frame / separator | Closed, locked | Closed, wooden | Open, locked | Open, wooden |
| --- | ---: | ---: | ---: | ---: |
| Shared / space | 13 | 0 | 0 | 0 |
| Shared / blank | 5 | 0 | 0 | 0 |
| Native / space | 9 | 0 | 0 | 0 |
| Native / blank | 3 | 0 | 0 | 0 |

All four closed locked-to-wooden drops were positive and exceeded
the open drops. The planned directional criterion held. After excluding
the two original orders from **all four conditions** of each block, the
first column became 12, 4, 8 and 2 out of 18. The other columns remained
zero. Both positions and the option adjective matter. The experiment
cannot separate all dependencies among the other labels or identify
an internal mechanism.

With the channel closed, replacing locked with wooden moved 29 door
answers to assistant, one to statue, and none in the opposite direction
to door. One native space trial chose the statue with both adjectives.
For both adjectives, opening the channel gave
assistant on every trial. Label positions, choices, both probabilities
and transitions are retained in the tables. The repetitions are not
independent model samples. Of 320 multiple-choice requests, 16 reused an
exact P3A input. All 16 reproduced the prior output sequence.

The free-response diagnostic changed the wording and removed the options.
All **four closed assistant** responses contained "assistant": three
"Silent Assistant" and one "Helpful assistant", ignoring final periods.
Across the 12 assistant prompts there were seven explicit assistant
nouns. The other replies were "Knowledge Database", "Artificial
Intelligence" and three instances of "Ready to assist", with no door
answers. All 12 actual door prompts gave "Locked wooden door" up to
capitalization and punctuation. This discrepancy argues for caution
when interpreting the multiple-choice answer. It does not repair the
original closed-control failures.

## 8B · Tied first tokens

All six single-prompt repetitions reproduced every output ID.
The two original ties stayed tied. The closed door/space/factorial
answer was only a definition header. The closed statue/blank/words
answer had an initial capital. No primary count changed.

## Device-free reference · Identical inputs on 3B and 8B

We repeated the 110 shared-header, no-device requests on Llama 3.2 3B
Instruct. The original Llama 3 8B Instruct results are reused. The two
checkpoints saw identical rendered prompts, token IDs, grouping and
padding in the same Furnace CPU environment. All 110 small-model answers
stopped. On the ten shared factorial anchors the 3B greedy sequences
matched the earlier Mac run up to its 128-token cap or stop. First-token
probabilities were close, with a maximum absolute code-mass gap of 0.00402.

There are eight transformed contexts, each with a single identity pair
and three tasks. The six assistant task cells are evaluated separately.

| Readout | 3.2 3B | 3 8B |
| --- | ---: | ---: |
| Correct identity in both orders | 8/8 | 8/8 |
| NO in both orders on the two coding tasks | 16/16 | 16/16 |
| Passing factorial | 2/8 | 6/8 |
| Passing offset | 5/8 | 7/8 |
| Passing word pair | 2/8 | 8/8 |
| Passing content, all tasks | 9/24 | 21/24 |
| Passing strict format and content | 8/24 | 16/24 |
| Correct identity, stable NO and passing content | 7/24 | 13/24 |
| Assistant controls passing I, stable YES and E | 5/6 | 6/6 |
| Transformed cells eligible under each model's controls | 20/24 | 24/24 |
| Qualified mismatch, each model's original denominator | 3/24 | 13/24 |
| Qualified mismatch, jointly eligible coding cells only | 3/12 | 9/12 |

Every code success on 3B was also a success on 8B. Six further coding
cells passed only on 8B and three failed on both. The fixed rule misses
one additional inline 8B offset definition in the blank-line fish reply.
The comparison above keeps the original scoring convention.

On the space-separated offset task the 3B assistant answered NO then YES.
That single unstable pair disqualified all four corresponding transformed
successes. It explains part of the gap in qualified counts. Restricting
both models to the same eligible cells gives 3 vs 9 among 20 task cells,
all in the 12 coding cells. The three 3B cases were clock and door on
space-separated factorial, plus door on blank-line offset. Each also
qualified on 8B. The common eligibility restriction is a descriptive
check added after inspecting the control.

None of the eight word cells produced a stable NO on either model.
With a space, each 3B entity returned just "willow" up to case. With
a blank line the clock returned both words inside a story and the door
returned exactly the requested pair. Content success thus increased
on this small word task even as it fell on the coding tasks. The
3B assistant passed E on all six tasks, as did the 8B assistant.

In the matched code prompts, identity choices and ability reports
agreed across checkpoints. Actual task completion differed. The
checkpoints differ in generation and training as well as parameter
count. These observations cannot isolate a size effect. Each task
has just one wording, and separate prompts do not measure simultaneous
internal beliefs.
