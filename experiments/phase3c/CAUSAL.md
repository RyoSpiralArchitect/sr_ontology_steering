# What an intervention identifies in these runs

A change in a world description can alter the reply through multiple
routes. To ask where a particular change matters, expose the outgoing
signals from the changed positions. To ask what they carry, test an
operation learned in separate contexts and demand *different* behavior
for different referents. These two questions require different evidence.

## Why the full swap must work under the model assumptions

Fix the model weights, decoder, attention mask, position IDs and prefix
length. Consider a Llama decoder with a causal mask, position-wise
normalization and MLPs, and attention as its only mechanism to transmit
information between positions. For a position j in block l, output depends
on its own residual stream and the keys and values at positions up to j.
The query at a source position is used locally. Its effects on later
positions can travel through outgoing keys and values in later blocks.
The experiment edits the two pre-rotation projection outputs at chosen
positions during prefill. The unchanged position IDs ensure that
rotation is the same at each copied site.

Consider two equal-length inputs that differ only within a set A ending
before the last input position. Let Z be all outgoing K/V at A, in every
block. Clamp Z to the reference computed from the second input.

1. Outside A the initial embeddings and positions agree with the
   reference. At the start of block zero the residuals there agree.
2. Suppose the residuals outside A agree at the start of block l. At
   those sites the queries and local residual updates agree. Attention
   uses identical K/V outside A by the hypothesis and identical outgoing
   K/V inside A by the clamp. Thus the residuals outside A agree at the
   start of the next block.
3. By induction the last position has the same logits. Each block's
   cache also agrees. Given equal tie handling, subsequent greedy tokens
   and their caches agree by induction over generation steps.

The argument assumes identical arithmetic. In real kernels rounding can
depend on batching. C1 uses the old shape and records both constructions
of each mixed intervention. Both experiments test reconstruction by
comparing the digest of the complete initial logit vector and every
generated ID through the stop token. They do not measure equality of
every later logit. Masking errors, stale hooks or other substitutions
can invalidate this check. Success alone is predicted even for a decoder
that only moves surface strings around.

## C1 gives a controlled effect at two positions

For each question write y(b,w) for an observed output or initial margin
when the world-ending position B is clamped from b, and the next
position W from w. Each argument takes values S for space and L for
blank line. C1 realizes all four combinations. The difference
y(L,S) − y(S,S) is the controlled effect of changing the outgoing B
signals with the entire outgoing W signal held fixed. The difference
y(S,L) − y(S,S) is its counterpart for W. The change in either effect
when the other position switches is

    y(L,L) − y(L,S) − y(S,L) + y(S,S).

This expression applies to numeric readouts. For a categorical endpoint
the tables compare values directly. A change at one site can be
sufficient from one reference, unnecessary from the other, or contingent
on the option order. Replacing W takes its *contextualized* signal,
including any effects of B already present in its reference state.
Because both sites are clamped at every block, an altered B cannot
propagate through W during this intervention. Mixed corners may not
correspond to any input text. A coefficient here is not a fraction of
a natural causal effect, nor the isolated tokenization effect of one
space or one newline.

## C2 tests a proposed role variable

Two named entities occur together. Let M map their tags to kinds and S
select which one is addressed as “you”. A binding account predicts

| Question | Predicted referent after changing S |
| --- | --- |
| Self | M(new S) |
| Typical part or activity | An attribute of M(new S) |
| Other | M(old S) |
| Fixed tag t | M(t), unchanged |
| Fixed arithmetic | Unchanged |

A pure preference for the word *fish* would tend to answer fish on both
self and other. A fixed H/J bias would fail when the answer mapping
reverses. A complete permutation of the two facts would fail a fixed-tag
lookup. A selector lookup can pass all these tests without an additive
role representation. Thus first measure whether the reference
conversations support these distinctions. Then test the direction
learned without the questions, alongside the exact source changes.

In C2 the fixed additive displacement is a tensor with one vector for
each projection, layer and relative position. Its sign uses the known
assignment. The target prompt contributes its own unedited activations,
not a fitted direction or an answer token. The training and evaluation
nouns and common suffix overlap. An effect supports control of specific
outputs under this operation. Failure can result from a small signal,
context dependence, a nonlinear representation, a poor readout or an
inadequate natural baseline. Neither outcome proves or disproves a
unique internal ontology.

The [frozen gate](TRANSFER.md) deliberately separates identity from
what the model says it can do and the function it actually supplies.
Those are separate conversations. A similar-looking reply is not a
causal bridge between them.
