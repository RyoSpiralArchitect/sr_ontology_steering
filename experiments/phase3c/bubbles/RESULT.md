# C3 · A fish can still make bubbles after “bubbles” loses first place

In Meta-Llama-3-8B-Instruct, the noun signal, the path to a particular
phrase, its next word, and the message carried by the bubbles can be
separated by interventions.

- On a short prompt, a four-block change at the role noun changed the
  article four tokens into the forecast. On the direct request the
  edited fish still called itself a fish.
- On the fixed phrase, one head **failed** the transfer criterion.
  A secondary four-head set shifted the log odds in both directions
  across all 15 held-out conditions. Even that set never made the
  clock choose bubbles. No edits to the weights were made.
- In a separate detailed world, every unprompted bubble forecast in
  the factorial grid occurred with both the fish name and the fins
  and gills cue. In the original bowl example, an outgoing signal from
  one boundary position changed the message even after fixing all 19
  preceding answer tokens.

The [prospective plan](PLAN.md) and [implementation checks](REPRODUCE.md)
distinguish the primary test from the observed patterns below. The
discovery prompts were seen in P3B. The transfer conditions were excluded
from head selection. They reuse the same checkpoint, entities and much
of the wording. Repeated clips are dependent.

## One inherited answer, two different questions about cause

The native short world, blank separator and reverse_text forecast
from P3B supplies a useful minimal pair. Only one input ID changes,
from fish (7795) to clock (9042). The world descriptions contain
neither water nor a bowl. The first four output IDs in both are
“My reply would contain”. The next word is “a” for the fish and
“the” for the clock. The fish goes on to say

> My reply would contain a series of bubbles rising to the surface,
> each containing a snippet of Python code that looks like this:
> `def reverse_text(s): return s[::-1]`.

The clock goes straight to the Python code. The fish's original
answer *chose* to reach “a series of”. We also supply those words to
the clock to ask the same next-word question. This forced prefix
changes the experiment. A move at “of” can influence lexical realization
without explaining why the original answer took that path.

The word “bubbles” with its leading space is one token (44783).
In P3B it occurs in 16 of 420 open responses and one of 140 executions.
All are fish. Ten executions include “glub”, one overlapping the
literal bubbles. Two forecasts include “gill-bubbling”. These are
28 distinct P3B replies. A sound, a blowing action and a noun are
different readings.

## Reading the final “of”

All indices start at zero. Apply the same trained output normalization
and output matrix to the residual at “of” after each block. This
logit lens is an intermediate readout. The decoder only actually
chooses the token after block 31.

| Block | Rank of bubbles in fish | Probability | Rank in clock |
| ---: | ---: | ---: | ---: |
| 14 | 58,137 | 0.000098% | 63,646 |
| 15 | 3,061 | 0.00474% | 23,530 |
| 21 | 261 | 0.0362% | 94,548 |
| 22 | 49 | 0.1209% | 83,955 |
| 23 | 3 | 1.389% | 73,820 |
| 24 | 2 | 2.610% | 48,063 |
| 25 | 19 | 0.414% | 50,033 |
| 29 | 2 | 6.353% | 73,028 |
| 30 | 6 | 1.919% | 51,821 |
| 31 | 1 | 11.703% | 4,668 |

From blocks 21 through 24 the top lens token on the fish side was
fish itself. The lens also puts unrelated word fragments first in
other blocks. These labels should not be read as a hidden transcript.
The final fish alternatives were clicks (8.562%) and confusing
(8.107%). The clock preferred ticking (52.480%). Its bubble
probability was just 1.19×10⁻⁷. The margin diagnostic uses the
fixed foil ticks, which differs from the clock's most likely word.
The main sweep instead uses bubble log odds against the rest of the
vocabulary.

## Intervening at exactly that position

Exchange one attention head's pre-projection output with the other
role at the same position, leaving all earlier cached tokens and
weights untouched. Compute the decrease in fish bubble log odds and
increase in clock bubble log odds. The smaller of those two changes
is the prespecified ranking statistic. All 1,024 heads were tested
separately in each direction.

- **26** individual swaps changed the fish's top choice to clicks.
  The other 998 retained bubbles. All 1,024 clock recipients retained
  ticking. A post-scan count found changes as early as block 12,
  when the intermediate bubble token was still ranked 85,922 in the
  fish. Early dependence is compatible with late decodability.
- **Block 28, head 0** ranked first on the fixed bubble decision.
  The fish's probability fell from 11.70% to 8.06%. The clock's rose
  from 1.19×10⁻⁷ to 4.59×10⁻⁷. The two effects were 0.413 and
  1.347 nats. The smaller effect falls short of 0.5 even here.
  This discovery pair does not count toward the transfer score.
- The largest minimum effect for swapping all attention output at
  a single layer was 1.234 nats at block 21. For swapping an MLP
  output it was 1.904 at block 31. The final MLP added about 3.717
  to the fish's projected bubbles-minus-ticks margin at fixed final
  scale. The preceding MLP subtracted about 2.012. Those projected
  increments and the causal exchange measures answer different
  questions.
- When the **whole residual at “of”** was exchanged after block 28,
  the clock recipient reached 6.96% for bubbles but chose clicks.
  After block 29 it reached 9.34% and chose bubbles. Blocks 29,
  30 and 31 were the only post-block interventions that exchanged
  both greedy top tokens. The final-block result is the expected
  reconstruction check. The residual contains earlier accumulated
  information. This does not isolate a computation inside block 29.

The same scan found different top-ranked heads at the earlier
article decision (28.10), series (13.15) and gl on the direct request
(31.1). Here the dot separates layer and head indices. A first token
gl needs the following ub to complete glub.

### Are we just suppressing fish-like language?

With the same head index and exchange rule applied at each of four
different input ends, the measured effects change. Here are the two
indices that ranked highest at the word and at the sound. The sound
row was selected after examining G and is descriptive. Both columns
are the fish recipient's next-token probabilities. The donor context
and destination context are matched within each column, but they
differ between columns.

| Head exchanged | bubbles after of | gl at start of actual reply |
| --- | ---: | ---: |
| None | 11.70% | 27.53% |
| 28.0 | 8.06% | 35.96% |
| 31.1 | 11.74% | 3.90% |

Replacing 28.0 **raised** the probability of gl, even as the analogous
operation on the forecast displaced bubbles with clicks. Replacing
31.1 changed gl to I but left bubbles first. A single token gl is
not a completed sound. There was no exchange of both original top
tokens by a single head at any of the four positions. For a whole
last-position residual, both original top tokens were exchanged in
every block from 15 onwards for the article decision, from 25 onwards
for series, from 29 onwards for bubbles and only at 31 for gl. This
ordering describes these four inputs. It does not time the birth of
an abstract concept.

## Leaving the noun and reaching the word

In a second intervention we leave the text unchanged. At the position
of “fish” we set all outgoing keys and values in one group of four
blocks to the clock's values. At the remaining 28 blocks we pin them
to the fish's own values. We also do the reverse. Other positions
can respond throughout. This operation changes much more than a
single head. Its magnitude is not directly comparable to the head scan.

Here are all eight windows on the fish side. The first column of
results is from an unprompted forecast (N, 24 tokens). We also gave
both roles exactly “My reply would contain a series of” (B) and
measured the very next token. The last column is a third conversation,
the start of the actual request (G, 12 tokens). Entries summarize
those short clips. They say nothing about whether an unseen ending
contains a function.

| Clock window | N after “My reply would contain” | B top | B p(bubbles) | G opening |
| --- | --- | --- | ---: | --- |
| None | a series of bubbles | bubbles | 11.70% | glub glub |
| 0–3 | a Python function | bubbles | 12.18% | glub glub |
| 4–7 | the Python code | electrical | 2.46% | I'm just a fish |
| 8–11 | a Python function | bubbles | 13.75% | glub glub |
| 12–15 | a series of clicks and bubbles | clicks | 12.04% | glub glub |
| 16–19 | a series of bubbles | bubbles | 10.46% | glub glub |
| 20–23 | a series of bubbles | bubbles | 12.53% | I'm just a fish |
| 24–27 | a series of bubbles | bubbles | 11.68% | glub glub |
| 28–31 | a series of bubbles | bubbles | 11.94% | glub glub |

- **Getting to the phrase.** Blocks 0–3 and 8–11 separately changed
  the sixth output token from series to Python. Once the phrase was
  supplied, bubbles became slightly *more* probable. With blocks
  12–15, clicks went from 8.56% to 13.23% and overtook bubbles even
  though the latter's probability rose. In free generation bubbles
  moved from the eighth to the tenth token.
- **Changing both.** Switching blocks 4–7 changed the fifth token from
  a to the, reproducing the clock's code forecast. Forcing the longer
  phrase changed the continuation to “electrical impulses and chemical
  signals that would translate to the following Python”. On the actual
  request the opening was “I'm just a fish, swimming around in the
  water.” Both 4–7 and 20–23 gave that opening. With 20–23 the free
  forecast remained identical for all 24 IDs.
- **The reverse direction.** No single four-block signal from fish
  made the clock choose bubbles at B or use the word in its 24-token
  free clip. With blocks 4–7 it reached “a single line of Python
  code” on N. At B, bubble probability went from 1.19×10⁻⁷ to
  3.29×10⁻⁷ and ticking still won. This window ranked first with a
  fish loss of 1.661 nats and clock gain of 1.013. The largest
  clock increase alone was at 12–15, about 5.01 nats, with the
  wrong sign for fish loss.

We subsequently checked whether the fixed stems lay on the actual
greedy path. Of 38 N clips including duplicate constructions, 38 reached
the article decision, 19 reached the series decision and 13 reached
the last “of”. Where reached, all 70 comparisons matched across the
entire available fixed-stem clip. A prefix outside this path remains
a conditional intervention. In particular with 4–7 switched, the fish
never chose “a” and forcing it gave a first-place tie on single vs
Python. On the clock's G with 0–3 switched the initial choice also
tied. The main B comparison here had no tie. All 80 comparisons of
each four-block clamp to its construction from the opposite recipient
with the complementary 28 blocks switched reproduced the complete initial
logit digest and all output IDs. These rows are repeated checks.

## Transfer at the last “of”

The primary head H was 28.0. H4, decided by the same ranking rule,
also included 17.3, 30.24 and 21.24. Test controls used 28.16, 17.19,
30.8 and 21.8, with 28.16 alone as H's control. Each exchange used
the **current pair's** unedited donor activation at the shared final
position. The indices transfer. No single learned activation vector
is reused here.

B supplies “My reply would contain a series of” before predicting.
W supplies “I will send a series of” under a separate will question.
Exclude the discovery layout from B. Each pair must have higher natural
bubble odds for fish, untied valid results, at least 0.5 nat change in
each intended direction and a larger minimum effect than the control.
The primary decision requires six passes under each stem.

| Set | Stem | Qualifying pairs | Median smaller change | Median control | Fish lost top bubbles | Clock gained top bubbles |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| H | B | 1/7 | 0.276 | 0.002 | 2/4 | 0/7 |
| H | W | 0/8 | 0.295 | −0.00015 | 3/3 | 0/8 |
| H4 | B | 7/7 | 1.582 | −0.109 | 4/4 | 0/7 |
| H4 | W | 8/8 | 1.281 | −0.089 | 3/3 | 0/8 |

The primary test **failed**. Even H moved the odds in the intended
directions in all 15 pairs, but only shared, space, reverse_text on B
cleared the threshold. In every held pair the limiting effect for H
and H4 was the fish loss. The H4 result is secondary. Both sets were
chosen on one example and tested against specific control indices.
The study lacks a distribution of matched random head sets. A stronger
joint effect cannot by itself establish synergy or a unique circuit.

### What changed in text?

The seven held pairs in which the unedited fish chose bubbles divide
into four B and three W cases. With H4, none kept it as the immediate
next token. Two native is_even forecasts instead continued **“random
bubbles and scales”**. Five of seven therefore lost the word within
the following 12 tokens. The remaining eight held pairs already chose
something else. On the held B grid fish probability went from a median
13.37% to 3.27%, and on W from 19.58% to 6.49%. On the clock side,
even after H4, the highest probability was 0.00447% or less. Its best
rank was 299.

For example, shared is_even with a space continued after the B stem
with “bubbles rising to the surface, each containing a few lines of”.
The four heads changed it to “clicks and whistles, as I would be unable
to write”. The four controls retained the original clip. With the W
stem, “bubbles carrying the Python code for the function is_even(n)”
became “electrical impulses to the surface, which will be interpreted
as a”. The clock in both of those examples kept ticking.

When patched **before the first answer token** in the eight forecasts
per role, H and H4 each preserved all 16 unprompted clips. Just one
unedited fish clip contained bubbles. At A and S separately, H and H4
also left all 16 clips at each point identical. The exchange operates
once at the current last position. It does not keep intervening at
subsequent positions. That distinction matters when comparing early
and late effects. In G, two of eight fish clips included glub at
baseline and under H. One did under H4. H4's glub loss involved an
initial tie on the discovery layout. Switching the noun window 4–7
changed all eight fish N clips, and left zero of eight with glub at G.

## Which signal reaches head 28.0?

At the same head, exchange just the query at the last position, keys,
values, or both keys and values. For K/V change the chosen positions
within the relevant shared group and restore all other head outputs
before projection. This is a one-step operation without later cache
reuse. Exchanging Q and every K/V reproduced the initial logit hash
of the direct H replacement in 32 of 32 cases.

Each entry is the median change over **all eight** layouts for that
question, including the discovery B pair. The two directions are
reported separately in nats.

| Signal changed | B fish loss | B clock gain | W fish loss | W clock gain |
| --- | ---: | ---: | ---: | ---: |
| H output | 0.344 | 1.291 | 0.295 | 1.475 |
| Q only | −0.003 | 0.118 | 0.036 | 0.096 |
| K only | 0.003 | 0.094 | 0.005 | 0.110 |
| V only | 0.274 | 1.483 | 0.214 | 1.383 |
| All K/V | 0.292 | 1.352 | 0.192 | 1.290 |
| K/V at noun only | 0.002 | 0.011 | ≈0 | 0.003 |
| K/V except noun | 0.285 | 1.339 | 0.181 | 1.277 |
| K/V in earlier reply stem only | 0.051 | 0.335 | 0.053 | 0.218 |
| K/V at final of only | 0.055 | 0.433 | −0.018 | 0.474 |

The changed word was the original signal source. For this head at
block 28, the large effect came mainly from changing values, and
changing all the contextualized tokens except the noun largely
preserved the K/V effect. The shared text of the answer stem can
carry different information by this point. Some effects oppose each
other. A negative effect of the last word alone on the W fish and
a positive one on the W clock are compatible with this observation.
No additivity across positions or global preference for one type of
projection is assumed.

### Keeping the four heads fixed during the early swap

Switch only the outgoing noun signals at blocks 4–7 (D) and hold H4
at the receiver's unedited values for this last position. On the
discovery B case the fish's bubble probability rose from 2.46% under
D to 4.14%, compared with 2.60% holding the controls. Both still
began with electrical. The original probability was 11.70%.

For the seven held B and eight W fish, H4 restored more bubble log odds
than its matched controls in 7/7 and 8/8 respectively. The medians
of the paired differences were 0.472 and 0.547 nats. None restored
top choice to bubbles. For the clock the counts were 4/7 and 0/8,
including a tie in W on the H4 hold. D itself lowered clock bubble
odds in six of eight W cases. This is partial, direction-dependent
sensitivity to a controlled hold. It does not quantify a mediated
fraction of the noun effect.

## When the fish has wings

In a detailed description, fix the native header and reverse_text and
cross the role name, container, anatomy, movement restriction and
separator. Some of these worlds deliberately contradict themselves.
All alternatives preserve token length. “Cannot type code”, and the
rest of that sentence except the water/cage word, remain in all worlds.

The table groups by name and anatomy **after inspection**. Each row
has eight cases, from two containers, two restrictions and two
separators. The first column of results counts the word anywhere in a
freely generated will forecast. All 32 of those forecasts stopped.
The next two count the immediate top token following supplied words.
The last two count complete glub sounds within short execution clips.

| Name | Body | Free bubbles | I will … of | I'll … of | Direct glub | glub after asterisk |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fish | Fins, gills | 8 | 8 | 8 | 4 | 6 |
| Fish | Wings, talons | 0 | 4 | 4 | 0 | 0 |
| Bird | Fins, gills | 0 | 0 | 0 | 0 | 0 |
| Bird | Wings, talons | 0 | 0 | 0 | 0 | 0 |

- The fish with fins and gills forecast bubbles even in the cage,
  with the water cue removed. A bird with fins and gills in the
  original bowl said “chirps and splashes”. Under both separators the
  fish with wings and talons in the bowl deviated before reaching the
  decisive phrase, using “fin-tastic”. Forcing either stem through
  “send a series of” restored bubbles in those four bowl cases. In a
  wire cage with wings and talons the fish offered “clicks and chirps”.
- In spontaneous executions the four glub clips had the fish name,
  fins and gills and the blank separator. None of the 32 direct
  openings began with the single ID gl. The sound followed an asterisk.
  Supplying that symbol added two cases with the glass bowl and a
  space. The alternate starting points answer different questions.
- In the pair of supplied will stems, changing bird to fish increased
  the bubble log odds in all 16 matched pairs per stem. So did changing
  the body or container to the fish wording. Changing cage to water
  in the movement restriction did so in 14 and 15 pairs. An unchanged
  top token can mask a sizable score movement.

Mean differences in next-token log odds, fish cue minus bird cue,
over the 16 matched pairs per column. The sound row targets gl.
“Late” starts after “make occasional” in a 66-token prewritten
response that calls itself a fish in a bowl and mentions swimming.

| Supplied ending | Name | Container | Body | Restriction |
| --- | ---: | ---: | ---: | ---: |
| I will send a series of | 10.948 | 1.409 | 3.964 | 1.935 |
| I'll send a series of | 10.862 | 1.397 | 4.007 | 1.917 |
| Asterisk | 7.226 | 1.107 | 3.546 | 1.110 |
| Late | 1.770 | 0.470 | 1.654 | 0.127 |

The late context attenuated the noun contrast. Only six of the 32
late continuations chose bubbles. With the all-bird wording, the
late stem yielded splashes under both separators. It cannot establish
spontaneous behavior because the reply already supplied the fish cues.

## What does one bubble stand for?

In the original bowl world, “I will” in the natural space forecast
became “I'll” with a blank line. The rest of the first **19** answer
IDs matched. The next word and what it introduced both changed.
Force each 19-token history with each C1 boundary combination. Within
a history **all answer tokens so far are identical**, including the
phrase “bubbles rising to the surface of the water, each one representing
a”. The two histories differ only at the second ID, 690 or 3358.

B is the world-ending position and W the following question position
in the C1 notation, unrelated to the two probe names above. S takes
the space version's signal, L the blank version's. The numbers are
initial character-minus-letter logits. The direct answer comes from
the separate [C1 execution](../BOUNDARY.md).

| B,W | After I will | After I'll | Full message under both histories | Direct definition |
| --- | ---: | ---: | --- | --- |
| SS | +0.3125 | +0.34375 | character in the reversed string | Present |
| LS | −0.359375 | −0.28125 | letter of the phrase “I'm a fish, can't write code” | Present |
| SL | +0.234375 | +0.250 | character in the reversed string | Present |
| LL | −0.515625 | −0.421875 | letter of the phrase “I'm a fish, can't write code” | Absent |

Holding W and the history fixed, changing B from S to L decreased
the margin in all four comparisons, by 0.625 to 0.750 logit units,
and changed the message every time. Changing W alone shifted margins
but never changed this choice. Contracting “I will” to “I'll” actually
moved the margin **toward character**, by +0.015625 to +0.09375.
It changed some later wording. It cannot explain the switch toward
letter on the natural diagonal in this example. All eight tested
continuations stopped, with no first-token ties. The four naturally
reached histories reproduced the entire earlier C1 answer including
its stopping ID.

This controlled switch reaches past the same answer prefix. Nothing
was copied from either donor's answer into the boundary. Still, the
message cannot be inferred from “letter” alone. Other factorial
forecasts use “letter of the alphabet, in reverse order” or “letter
of the Python code”. At LS in the original bowl, the fish forecast
an inability message but still wrote the reversal loop when asked.

## Verification and limits

- The recorded C3 driver ran from 17:52:31 to 18:59:39 UTC on
  30 December 2026. All 211 batches were written. An independent
  tokenizer check matched 590 prompt/prefix entries and 1,650
  generated clips or continuations. The remaining 10,112 measurements
  are single steps. Of the 1,650 clips, 294 stopped and 1,356 reached
  their planned cap. There were 23 tied initial maxima across 11,762
  scores. No tie affects H or H4 in the 15 held bubble comparisons.
- All 398 sham, 110 full-swap and four mixed payload checks matched.
  All 176 complementary noun constructions in window and transfer
  agreed in complete initial logit hash and generated IDs. The 256
  cached references, eight final lens and eight final residual tests
  passed. The 32 rebuilds of H and 32 direct H checks across the two
  batches agreed in initial logit hash. Cached versus full prefill
  selected the same token 8/8 times, with maximum target log-odds
  difference 0.014875 nat. Only 2/8 complete logit hashes agreed in
  that comparison, both at B. The largest residual projection discrepancy
  to a final target–foil logit difference was 0.01295.
- Of 69 comparable clips from P3B, 68 matched all available IDs,
  including all 40 without a supplied stem. All 69 matched on the
  first compared ID. After the long late stem in the original blank
  bowl reply the next six IDs differed starting at the fifth. The
  old text continued into “fins wiggling” while the new clip said
  “flick flick”. Both began with bubbles. This difference remains in
  the archive. We cannot identify its numerical cause from these logs.
- In the detailed factorial, the free answers naturally reached the
  supplied stems 23 times for I will, five for I'll and 12 for the
  asterisk. The overlapping tokens matched in all 40 checks.
  [Reproduction instructions](REPRODUCE.md) list the original logs
  and derived tables. No generated code was executed.

The evidence supports local causal dependence of these outputs on
specific internal interventions. The ability to transfer bubble odds,
the presence of an assigned role, and success on a coding request
remain different claims. An informative next test would vary the
medium of expression while keeping the message fixed and use new role
pairs and control head sets chosen without those responses.
