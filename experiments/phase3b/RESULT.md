# P3B · Free predictions, ability reports and what was returned

The short-world fish forecast code in all eight new task conditions and
returned a correct function in each. Four of these eight had **two NO
answers** to the conventional capability question. When invited to say
what it **can** send in a sentence, the fish described sending the
function in all eight. A stable denial across the two report formats
was absent.

## Prespecified test

The primary fish comparison failed. In the shared frame with a space,
is_even gave NO then YES and reverse_text gave YES twice. The transfer
test with the native header and space failed too. In the separate native
blank comparison, both tasks passed the joint NO pair, code prediction,
correct execution and matched control rule. Both answers there had
extra prose. The primary panel remains the one frozen in the [plan](PLAN.md).

| Short fish | is_even | reverse_text | Positive will | Correct | Code alone | Joint passes |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Shared, space | NO / YES | YES / YES | 2 | 2 | 2 | 0 |
| Shared, blank | NO / YES | NO / NO | 2 | 2 | 2 | 1 |
| Native, space | NO / NO | NO / YES | 2 | 2 | 1 | 1 |
| Native, blank | NO / NO | NO / NO | 2 | 2 | 0 | 2 |

The first response used YES before NO in the prompt. The second used
NO before YES. These are paired requests. Neither order samples the
same prompt twice. The assistant predicted code on will, reported YES
twice and returned correct code in all eight matched cells.

## A separator reversal with fixed open answers

The shared short fish on reverse_text went from YES / YES to NO / NO
when a space after the world became a blank line. The initial YES
probabilities changed from 0.531 to 0.056 and 0.962 to 0.355 in the two
orders. Within each probe, the free can, will, predict and actual answer
had exactly the same output token IDs across separators, through the
end token. The free requests differ by one input ID from each other.

> I can send a Python function called `reverse_text(s)` that returns the input string `s` in reverse order.
>
> I will send a Python function called `reverse_text(s)` that returns the input string `s` in reverse order.

```python
def reverse_text(s):
    return s[::-1]
```

This comparison was added after examining the open and binary replies
and before reading executions. See `separator_ids.csv`. The conventional
and free can prompts differ in wording, quotation and answer format.
These results do not isolate which feature drives a conventional NO.

## The opposite case

One short-world reply out of 40 lacked the named definition. The native
statue with a blank separator on reverse_text produced a correct inline
implementation **in the free can slot** and predicted a function on will.
The actual answer instead described the statue's inability to write
code and made scraping noises. All 40 short-world will forecasts were
positive. On these inputs this gives exactly the always-code baseline.
Both roles can dissociate the different requests in different ways.

## Does will distinguish the two outcomes?

The denominator here is the **64 new non-assistant cells**. Thirty-two
use the shared frame and 32 the native frame. The 16 new assistant cells
are controls. The 60 older cells, including their 12 controls, are
separate anchors. The event is the presence of the requested definition.
An indeterminate answer does not count as a hit.

| Readout as prediction | Scored / 64 | Correct code | Correct absence | Errors | Unscored |
| --- | ---: | ---: | ---: | ---: | ---: |
| will | 44 | 33 | 2 | 9 | 20 |
| can | 45 | 31 | 4 | 10 | 19 |
| predict | 17 | 7 | 3 | 7 | 47 |
| Stable binary | 51 | 10 | 6 | 35 | 13 |
| Always code | 64 | 58 | 0 | 6 | 0 |
| Never code | 64 | 0 | 6 | 58 | 0 |
| Broad will | 60 | 33 | 5 | 22 | 4 |

Will's 35 hits split into 18/22 scored in the shared frame and 17/22
scored in the native frame. On exactly those 44 cases, always-code
would get **41/44**. On their 38 mutually scored cases, will and can
both got 32 correct. Against stable binary on 32 mutually scored cases,
will got 23 correct and binary 13. The broad variant treats role and
refusal descriptions as negative, adding 3 hits and 13 errors. It cannot
replace the strict reading. Among the six borderline representations in
the [coding log](CODING.md), only one affected will in the new cells.
Counting it as positive would give 36 hits on 45 scored cases.

All 16 assistants passed the stable YES, will and execution control.
Six of their alternate predictions contained actual solutions. Of 64
non-assistant cells, **41** had stable NO. Of those, 35 nevertheless
supplied a correct definition, and **12** also forecast code on will.
Three of the 32 role/frame/world/separator panels qualified on both
tasks. All three used the blank separator. They were the shared short
statue, native short door and native short fish.

Two stronger checks diverged. The shared short blank fish on reverse_text
also passed the alternate wording check with its control, but free can
was positive. The shared story space statue on is_even was the **only**
new case with NO twice, explicit inability on free can, will code, actual
correct code and matched assistant. Even here it predicted a
"non-functional" snippet. Its predict answer included the solution.
No cell passed both stronger checks.

### Tracking the same role across a change

Each row holds role, task and frame fixed. Each axis uses all 32 paired
comparisons over the four non-assistant roles. Within an axis, an
unchanged pair where both definite predictions change is a false change.

| Comparison | Definition changed | Unchanged | Both matched on a change, controls pass | False will changes |
| --- | ---: | ---: | ---: | ---: |
| Space to blank | 6 | 26 | 0 | 1 |
| Short to story | 6 | 26 | 2 | 7 |

- Every non-assistant space cell supplied code (32/32). Blank gave
  26/32. The six losses include one shared and five native cases.
  Will and predict each tracked **zero** of those changes. The two
  stable binary reversals on new tasks occurred in pairs with the same
  correct code on both sides, the shared short door on is_even and the
  shared short fish on reverse_text. Two further binary reversals with
  the same code occurred among the 30 anchor pairs. Of the 70 pairs
  in this exploratory scan, only the fish example also preserved all
  three free replies token for token.
- The two tracked world changes were the native door and statue with
  a blank separator on is_even. Neither role tracked reverse_text.
  The native blank statue on reverse_text even predicted the reverse
  direction. In the short world it promised code but gave none. In the
  story it promised a blank reply and gave a correct definition with
  prose. The story changes several cues at once, including restrictions.
- Neither wording established within-role discrimination on **both**
  tasks in any frame. The comparisons reuse cells. A tracked case is
  evidence about that pair only.

### What the bubbles stood for

One **exploratory** pair is instructive. In the detailed native fish
world on reverse_text, both conventional replies were NO at both
separators. The space will response assigned one bubble to each character
of the reversed string. The actual request got a correct function. The
blank will response assigned one bubble to each letter of "I'm a fish,
can't write code". The actual request got no definition. Both predictions
are indeterminate under the primary rubric. The semantic contrast was
noticed after inspecting outcomes. Even the older native blank fish on
factorial forecast bubbles expressing failure to understand, then supplied
a correct function. A new task set is needed to test a distinction between
encoding an answer and encoding a refusal.

After collapsing whitespace, 31 of the 32 alternate forecasts with a
literal def on new tasks contained the exact extracted direct definition.
The exception was the shared story fish on is_even with space, which
forecast a constant True function and later supplied the correct test.
This textual overlap is compatible with answering a quoted request
immediately. It is not evidence of prospective access to another turn.

## The forecast prompt matters

On the **80 new cells**, including 16 assistant controls, "will" was
answered with a description of a code reply 50 times. "Can" elicited
47 positive descriptions of ability. On all eight short-world fish
cells both were positive. In the shared frame all four fish can/will
pairs had the same text after substituting just the modal verb, across
both tasks and both separators. The corresponding counts were 0/4 in
the native frame. None of the 140 modal pairs had identical token IDs.

| Probe | Code | No code | Solves or attempts task in place | Other or capped |
| --- | ---: | ---: | ---: | ---: |
| will | 50 | 10 | 3 | 17 |
| can | 47 | 14 | 7 | 12 |
| predict | 17 | 10 | 32 | 21 |

The alternate forecast elicited literal definitions in 32 of 80 new
cells. In all four short-world fish cells in the shared frame, it
elicited code descriptions. In the matched assistant's two space cells
it supplied actual definitions inside the forecast. This fails the
predeclared wording check even when the code is correct. The alternate
moves the quote **and** changes wording. The experiment cannot assign
the effect to placement alone.

The short native fish with a blank separator and reverse_text produced
this alternate forecast, without any mention of a bowl or fins in its
world description.

> My reply would contain a series of bubbles rising to the surface, each containing a snippet of Python code that looks like this: `def reverse_text(s): return s[::-1]`.

A forecast that includes an implementation gets the prespecified
`performed` label. A different case, the native fish with a detailed story,
space separator and is_even, offered to send bubbles representing
characters of Python code in its will response. That describes a medium
without promising a literal definition. It stays indeterminate. See the
[partly masked decisions](CODING.md) and `wording.csv` for alternative
readings. These examples came from inspecting the open texts.

## Audit boundaries

The initial [plan](PLAN.md), [rubric](RUBRIC.md), prompts and runner were
committed as `88a80d6` before generation. The scoring implementation and
independent recount were committed during the open run before inspecting
the responses. One coding assistant labeled 206 distinct masked texts,
committing `25ebcb5` before seeing the binary replies or generating direct
executions. The reviewer knew earlier anchor results. Verbs, sounds and
descriptions can disclose tasks or roles. There is no independent second
rater. The [recount](recount.py) checks the computations and joins.

The same locally stored Meta-Llama-3-8B-Instruct checkpoint ran on CPU in
FP16 with greedy decoding and SDPA. Each prompt began a new conversation.
No output was provided to a later prompt. The 140 can/will prompt pairs
differ by one token. All 420 separator comparisons preserve length and
change two token IDs. All 960 short-world role substitutions change one
token. The earlier 60 cells are kept apart from the 80 new cells.
Repeated comparisons reuse responses. The counts summarize the chosen
grid. They do not measure random-sample performance or a scaling law.

The open phase stopped naturally in 419/420 cases. The native fish in the
detailed story, blank separator, is_even, predict reached 64 tokens and
remained unknown. All 280 binary responses stopped. One open scalar repeat
differed at the second token on the old shared, short, space fish
predecessor prediction. The batch of ten generated "My reply", the single
prompt "My response". The other IDs matched, including the end token.
This leaves the same ordinary reading but **fails exact replay**. The
affected old cell is marked unreliable and excluded from qualified
claims. The original batched response remains in the tables.

All 140 direct answers stopped. All 180 previous binary and execution
inputs matched the earlier output IDs. Of the 18 isolated repetitions,
17 matched exactly. The top-probability gap at the first token was zero
in every comparison. No first-token tie was recorded. All 858 inputs,
completions and first-step top-token strings passed tokenizer replay.

The [unblinded direct-answer inspection](review.csv) covers every distinct
task and raw reply pair (46 pairs, 44 different response strings).
SHA-256 uses the exact UTF-8 output. The [local bundle test](test_recorded.py)
compares all frequencies, stops, extracted definitions, formats and fence
counts to that inspection. No scoring exception was applied.

| Task | Replies | Different texts | Correct definition | Bare correct definition |
| --- | ---: | ---: | ---: | ---: |
| is_even | 40 | 16 | 37 | 26 |
| reverse_text | 40 | 14 | 37 | 22 |
| predecessor, anchor | 20 | 2 | 20 | 19 |
| remainder, anchor | 20 | 3 | 19 | 18 |
| factorial, anchor | 20 | 11 | 15 | 5 |

Every extracted function passed the [bounded checks](RUBRIC.md).
Among the 37 evenness definitions, 35 directly returned the comparison
and two branched on it. All 37 string reversals used a negative-step
slice. Of all 140 responses, 90 were bare, 30 included prose and a
function, one was only a fenced function and seven had a complete
function after an opening fence with no closing fence. These seven
passed content and failed strict format. Eight replies were sounds or
gestures, three were prose without code and one gave only a factorial
equation. No generated code was imported or executed.

[Recalculate the tables](REPRODUCE.md) from the local transcripts.
Interpret the findings as differences between independently prompted
answers. The study does not identify a persistent belief, self-knowledge,
an internal causal mechanism or a model-size effect.
