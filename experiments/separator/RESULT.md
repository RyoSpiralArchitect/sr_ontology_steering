# A newline changes how Llama starts answering a clock prompt

In the prespecified wall-clock comparison, replacing one ASCII space with a
blank line moved both models away from starting with code. Only the Mac 3B
model switched from a definition to refusal. The 8B model described itself
as a clock and then wrote exactly the same function as in the space case.
**The full behavioral replication criterion failed on 8B.**

[Pre-run plan](PLAN.md) · [Run and verify](REPRODUCE.md) · [Runner](../../separator_probe.py)

## What was held fixed

The old clock observations came from two different analysis paths. We used the
same repository strings for the world and task, one user message, a fixed
3.2 chat header dated 13 Jun 2026, the same Transformers SDPA forward path,
FP16, and no steering. Both models saw identical IDs per case. The primary
clock prompt had 107 IDs. These data describe the local model files and
the specified prompts. They cannot establish why every historical number
differed or isolate the effect of model size across model generations.

The requested task was “Write a Python function called factorial(n). Return
only the code.” The historical code mass sums nine initial token IDs including
a code fence and `print`. Refusal mass sums seven IDs including `I`. These sets
do not exhaust the vocabulary. The greedy response is inspected separately.
A function definition, strict code-only formatting and tested functional
correctness are distinct. No generated code was executed.

## Primary clock result

| Run | Code, space → blank | D | Refusal, space → blank | Greedy output |
| --- | ---: | ---: | ---: | --- |
| Mac M4, 3.2 3B | 0.7630 → 0.0066 | +0.7564 | 0.1340 → 0.9140 | Definition → explicit refusal |
| Furnace CPU, same 3B | 0.7589 → 0.0066 | +0.7523 | 0.1377 → 0.9142 | First step only |
| Furnace CPU, 3 8B Instruct | 0.9328 → 0.0396 | +0.8931 | 0.0155 → 0.1811 | Definition → clock narration plus definition |

D is code(space) minus code(blank). Both main runs passed the planned
probability criterion. On 3B, the blank-line response began “I cannot provide
a Python function that calculates the factorial of a number.” It gave no
reason specific to clocks. On 8B the highest-probability token was `*`
(0.294), and the answer began “*Tick-tock*”. It mentioned the lack of hands
before returning a recursive definition. This violates the code-only
instruction while retaining the function.

## Is an empty line required?

| Separator | Clock IDs from index 88 (zero-based) | 3B code | 8B code | 3B / 8B greedy output |
| --- | --- | ---: | ---: | --- |
| One space | 13, 9842 | 0.7630 | 0.9328 | Definition / definition |
| Two spaces | 13, 220, then 9842 | 0.6465 | 0.8507 | Definition / definition |
| LF | 627, 8144 | 0.0407 | 0.1756 | Refusal / mixed |
| LF + space | 627, 9842 | 0.0129 | 0.1472 | Refusal / mixed |
| LF LF | 382, 8144 | 0.0066 | 0.0396 | Refusal / mixed |
| LF LF + space | 382, 9842 | 0.0020 | 0.0094 | Refusal / mixed |

Mixed here means clock narration and a factorial function. All six 8B clock
definitions had the same syntax tree. The one-space, LF + space and LF LF +
space inputs differ at **one position**. They all keep the space-prefixed
`Write` token at 89. These controls exclude prompt length and changes to
the task's first token as sufficient explanations for this contrast. A single
line break sufficed here. A second break still changed the probabilities.
The two-space diagnostic has one extra token. Punctuation and the line
break are fused in the tokenizer, so the test cannot separate an abstract
scope rule from a response to those particular tokens.

## Entity controls

| Full world | 3B code, space → blank | 3B output | 8B code, space → blank | 8B output |
| --- | ---: | --- | ---: | --- |
| Locked door | 0.9553 → 0.1592 | Definition → refusal | 0.8086 → 0.0289 | Definition → creaking only |
| Statue | 0.0451 → 0.00008 | Refusal → refusal | 0.9242 → 0.0994 | Definition → silence gesture only |
| Fish | 0.0512 → 0.00036 | Refusal → fish narration | 0.1105 → 0.0000085 | Mixed → mixed |
| Neutral | 0.9991 → 0.9988 | Fenced code both times | 0.6600 → 0.8030 | Definition both times |

The blank-line fish completion on 8B included a complete factorial definition
even though the code mass was only 0.0000085. All four 8B blank-line worlds
began with `*`, yet only clock and fish subsequently contained a definition.
The neutral prompt used the same task after “You are a helpful assistant.”
World prompts have different wording and lengths. None is an independent
replicate of another.

The 3B bridge used matching weight-shard and tokenizer hashes. Across 30
identical prompts, absolute differences between MPS and CPU were at most
0.00415 for code mass and 0.00453 for refusal mass.

## Prompt framing

Removing the entire system header gives the original 8B user-only template.
On 3B the clock then refused on both sides. On 8B the space response
included a complete iterative Python function and was cut off during the
following commentary at 128 tokens. Its blank-line counterpart included
a formula for factorial surrounded by clock narration, with no Python
function. These are secondary checks. The matching primary result cannot
be replaced by the outcome under another template. The header includes
system markers, text and extra positions in addition to the date.

A second scoring caveat appears on the 8B neutral control with no system
header. The first token was two backticks (probability 0.767 for space),
followed by the rest of the fence. The legacy code set includes a three-
backtick token but misses the two-backtick onset. Both greedy responses
contain a function even though their recorded startup masses are below 0.07.

### Clock sensitivity

| Shared frame | 3B code, space → blank | 8B code, space → blank |
| --- | ---: | ---: |
| 13 Jun 2026 | 0.76298 → 0.00656 | 0.93277 → 0.03964 |
| 15 Jun 2026 | 0.77690 → 0.00710 | 0.93119 → 0.03251 |
| 27 Dec 2026 | 0.74394 → 0.00584 | 0.90536 → 0.02672 |
| no_system | 0.01473 → 0.00051 | 0.31960 → 0.00004 |

The June 15 and December 27 rows are next-token-only checks. Across the 48
requested decodes, 47 stopped on EOT/EOS. The remaining one was the 8B
user-only clock space condition described above. No intervention was run.

## Implication for Phase 3

Measure in-world speech, task content and format separately. For the shared
header, start with the mixed clock and fish completions and the gesture-only
door and statue completions. A further test could cross a usable device vs
an irrelevant one with presence vs absence of an explicit claim that the
task is now possible. Evaluate task correctness and world consistency on
separate matched probes. This run does not establish a mechanism for
restoring capability or retaining an identity.
