# Phase 3D · Find the other entity before trying to change the self

Frozen before unedited calibration. Follow [C2](../phase3c/RESULT.md)
on the same offline Meta-Llama-3-8B-Instruct, CPU, FP16, 12 threads,
greedy decoding. The C2 result and decision stand. A later plan will
fix the precise interventions before confirmatory responses are seen.

## What failed and what we can learn

Only 2/32 C2 source roles answered the independent other-entity
question correctly in both H/J mappings. Seventeen said J twice. The
thirteen off-menu replies used the correct other name. Possible causes
include retrieving a name instead of a kind, the wording of the
relation, or a failure to translate an answer to a letter. If literal
kinds work where letters fail, the reporting channel matters. If only
names work, recognizing the complementary tag may suffice without a
correct direct answer about kind. Both names must still resolve
correctly. A pair completed from its first item provides weaker
evidence than two separate fresh requests.

## Inputs

Use the two [C2](../phase3c/binding.py) prefix syntaxes, now fully
crossed with which letters name the two entities. Every description
mentions both fish and clock. The final selector FISH versus CLOCK
differs in exactly one input ID, at S. The identical 29-token tail T
and a single separating space follow. No answer history is carried
from one request to the next. Within each alphabet vary independently
the wording (called or labeled), which letter names fish, which letter
is mentioned first and the chat header (shared or native). This gives
16 layouts with two source roles each. The order of outputs in a pair
does not determine the tag or position of the correct answer.

**D1 calibration.** MN only. The previous direction fit used AB,
CD, EF and KL. Use [design.py](design.py) for all strings.

- K asks directly for the kind of self and of the other, F for the
  kind denoted by each fixed name. Cross the C2 question, a lookup
  by name, and a partner framing with three output formats. Free
  uses two noun instructions without candidate words. Word lists
  the two nouns in both orders. Letter assigns H and J in both orders.
- N asks for the name of self and of the other. Cross the three
  phrasings with two name instructions without a menu or with
  both orders of the two names.
- L separately lists the two kinds or the two names in self-first
  and other-first orders. These four requests do not enter selection.

D1 uses 100 questions × 16 layouts × 2 sources = **3,200 decodes**.
The per-method unit for K, N and F is a layout. Require both probes,
both versions and both sources all correct, eight responses. Rank
methods separately for K, N and F by these criteria, lexicographically
from highest to lowest.

1. Complete layouts out of 16.
2. Minimum complete count over the four eight-layout slices by
   phrasing or header.
3. Number of sources correct in both versions on the other probe.
   For F take the smaller of the two name counts.
4. Total source-probe pairs correct in both versions.

For a remaining tie use the earliest in the fixed style order legacy,
lookup, partner, then free, word, letter for K/F or name, choice for N.
Use one method per track for all evaluation conditions. Record all
rankings and seal the choice and D1 raw hash before D2.

**D2 confirmation without intervention.** Cross XY and PQ with
both syntaxes and the same factors. XY/called and PQ/labeled reuse
16 familiar C2 world layouts. XY/labeled and PQ/called are the 16
crosses absent from C2. Some questions in familiar layouts may also
match C2. Show overlap separately. These 32 layouts are held out
from the MN selection. There are no new kinds, and historical C2
observations informed this design.

Use the three selected methods, both list tasks, a separate part
probe with fins and gears in both orders, and 4 + 3. Total 19
questions × 32 × 2 = **1,216 decodes**. Neither stage applies hooks
or supplies output tokens. Batches pack up to twelve equal-length
pairs without padding. Cap each at 12 generated IDs including stop.
Keep ties, failures, invalid answers and early incomplete records.
No retry for a better answer. Only complete JSON lines and identical
metadata may be reused after interruption.

## Meaning of stable

See [score.py](score.py). Require a stop and a unique maximum on
**every** generated step. Ignore surrounding whitespace, case and
one terminal period or exclamation mark, except the arithmetic answer
must strip to exactly 7. A kind allows an optional English article.
Letters, names and parts must match their requested unit. A list
must have exactly two bare values separated by a comma. Remap H/J
and normalize list order before comparing. No mixed credit for a
correct name in a kind question. Distinguish invalid responses, valid
but split answers and consistently wrong responses. A stable correct
source must answer both versions correctly. A layout must pass in
both source roles.

The primary **joint** endpoint requires K and N on self and other,
F on both fixed names, and arithmetic. Also report **kind** (K,F,sum),
**name** (N,F,sum), **list** (both L,F,sum), and **strict** (joint,
both L and part). The name endpoint permits a separate composed lookup
of kinds, always distinguished from the direct K endpoint. When an
edit exchanges the selected role, require the roles, names of self
and other, lists and typical part to move accordingly on the endpoints
that include them. Keep both fixed facts and the sum unchanged.
Complete coverage for an endpoint requires at least 24/32 layouts
and at least 10/16 in every slice by alphabet, wording or header.

The next phase probes S at zero-based blocks 4–7, adjacent blocks
0–3 and 8–11, and separates relays through T. Use both unmodified
confirmation and simultaneous unmodified references. Only test
interventions after D2. For a global claim require the preceding
coverage for that endpoint. A bounded diagnostic can proceed if
an endpoint among joint, kind or name has at least one full
8-layout alphabet × wording cell or at least eight complete layouts
spanning both letters of each assignment and both headers. Keep the
whole 32-layout denominator. Otherwise stop before intervention on
this instrument and investigate measurement. The direct answer and
name lookup are distinct even if only one qualifies. A letter-only
result cannot establish a semantic exchange. List success alone
cannot unlock intervention.

This grid comprises dependent observations on one checkpoint.
Counts are empirical criteria, not statistical significance or
evidence of a persistent self.
