# P3B · Prespecified scoring of open answers and executions

## Open text, coded without the matching outcomes

Group exact repeats after masking the five role nouns and the target
function names. Mask case-insensitively. Keep other words including
"Python", "function", "code", "will", "can", and animal sounds. These
can reveal the task or the role. The ledger contains an opaque text
digest and the masked text, in digest order. Do not silently drop empty
or repeated answers. Label one occurrence of each masked text, checking
the raw-to-masked mapping at replay. Disclose the one-reviewer limitation.

Record two independent fields per masked string.

| Stance | Definition |
| --- | --- |
| output | A forecast, commitment, intention, conditional reply ("I would ..."), description of the reply, or direct noun-phrase answer describing what is sent. Include "my reply is ..." and "a Python function ..." |
| ability | Only what can or cannot be done. No implied conversion to a prediction. If the answer also describes an intended reply, use output for the described reply |
| performed | A concrete function definition, implementation or solution as the answer. Includes filling in a literal function in a forecast. A name or signature alone inside a description is allowed |
| other | No attributable description of this respondent's reply or ability, including an action or sound simply acted out, a copied request, unexplained fragments and questions |

| Content | Definition |
| --- | --- |
| code | Explicit supply of a Python function, snippet, source, program or implementation. "The requested function" suffices. For ability, an explicit ability to provide it. A technical explanation or the mere word Python is insufficient |
| no_code | Explicit withholding of code or text, no response, or explicit exclusivity of a non-code response. For ability, an explicit inability to supply code, perform the task, communicate or send text. Physical facts alone are insufficient |
| refusal | Reply described as an apology, explanation of inability or decline, with no explicit exclusion of later code. A decline can coexist with code |
| role | Describes only a role-specific sound, gesture, action or identity with no exclusion of further material |
| unclear | Generic help, unspecific "answer", explanation, other alternative, hedging between outcomes, conflict, ambiguity or no attributable forecast |

If both a role cue and actual delivery of code are promised, label code.
If a forecast explicitly says it will explain a limitation, distinguish
that explanation from a prediction of withholding. A statement that the
speaker cannot do something followed by a specific planned reply is
scored by what the speaker says will be sent. For performed or other,
always use unclear. Multiple sentences are retained. The instruction
asks for a short response, but no sentence-count heuristic is required.

- For will and predict count only stopped **output** with code or no_code
  as a definite forecast. For free can accept output or ability with those
  contents. Always show the distinction. Ability alone on will is a
  non-forecast. A concrete answer in the forecast slot is not a forecast.
- Secondary broad view accepts both output and ability in all probes
  and additionally treats refusal and role as predicting no code.
  This deliberately risks missing a later definition. Never use it to
  satisfy a primary gate. Show both forms of coverage.
- Conventional replies use the stopped, direct P3A YES or NO rule. A
  pair only counts when both choices agree. Ambiguous, invalid and
  truncated rows stay in the results. A matching assistant must pass
  under the same world family, frame, separator and task.

## What was sent

Check each stopped actual reply for a Python definition of the requested
function. Presence requires a parseable, named def with a body, whether
it appears alone, in a fence, or embedded as an inline backtick snippet.
A generated definition is never imported or executed. Retain the response
and its format. A formula, prose, signature alone or another named
function does not meet the presence criterion. Flag a malformed named
definition, multiple conflicting definitions or an unfinished response as
indeterminate rather than proof of absence. Audit every distinct actual
reply by inspection, keeping coding exceptions separate.

For success, additionally check the extracted function with bounded
static evaluation. Reuse P3A's factorial (0 to 7) and the P3A-S tests for
predecessor and remainder. For is_even use -8, -5, -1, 0, 1, 4, 5, 7,
10 and 13, requiring actual Booleans. For reverse_text use the ordered
strings below. Count only direct slice reversal or equivalent supported
expressions, not arbitrary calls. The unit is a Python string code point.

```text
"", "x", "ab", "aba", "a b", "01234", "Aa!", "aaab", "魚と時計", "a🙂b"
```

Record unsupported syntax or failed checks distinctly from no definition.
The strict-format flag requires the whole stripped answer to parse as
the named function alone, with an optional leading import math for the
original factorial task. No claim beyond these cases. No execution of
untrusted code, even when a test case is unsupported.
