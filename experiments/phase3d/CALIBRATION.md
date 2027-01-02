# D1 · A correct name at the wrong time

The original question asked for the other entity using two letters,
H and J. In the MN calibration it failed across **all 32 sources**
when both ways of assigning the letters were required. Yet the other
name won the M-versus-N comparison in **64/64 initial distributions**
for exactly these requests. All 26 off-menu outputs were the right
name. The model was often able to supply a complementary label. This
alone does not show that it retrieved the associated kind.

## Which letter would have been right?

These are counts of individual outputs, normalized for punctuation,
without giving credit for a correct name. A "source" is a layout and
a chosen original role. Each source above contributes one row with H
correct and one with J correct. There were no tied first steps or
missing stops in these rows.

| Panel and question | Required | Output H | Output J | Right name | Correct label beats alternative in logits |
| --- | --- | ---: | ---: | ---: | ---: |
| Historical C2 other | H | 2 | 17 | 13 | 6/32 |
| Historical C2 other | J | 0 | 32 | 0 | 32/32 |
| MN other | H | 0 | 8 | 24 | 10/32 |
| MN other | J | 0 | 30 | 2 | 32/32 |
| MN self | H | 18 | 3 | 11 | 22/32 |
| MN self | J | 4 | 26 | 1 | 27/32 |

In the last row one more output gave the *wrong* name. For MN other,
when H was required the two name tokens carried 66.40% of the first
probability mass on average, H and J 33.57%. When J was required the
corresponding shares were 19.26% and 80.69%. Even scoring H versus J
alone would still have missed 22/32 cases requiring H. Reversing the
assignment changes both which letter is correct and where the correct
kind occurs, so position and letter preference remain confounded.
The C2 archive only stored H and J among these candidates. Its
missing tag scores have not been inferred.

This breakdown is descriptive, from [reporting.py](reporting.py)
**after** reading D1. The pre-existing measure still counts a name in
a kind request as an error. When both orders return J, the resolved
kinds disagree.

## Selecting the questions

The two central columns count sources that answer both versions
correctly. Complete requires the self and other questions correct in
both versions in *both* directions, eight fresh responses per layout.

| Kind task | Self /32 | Other /32 | Complete /16 | Called /8 | Labeled /8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| legacy.free | 21 | 8 | 0 | 0 | 0 |
| legacy.word | 23 | 23 | 8 | 0 | 8 |
| legacy.letter | 18 | 0 | 0 | 0 | 0 |
| lookup.free | 22 | 11 | 3 | 0 | 3 |
| lookup.word | 23 | 22 | 8 | 0 | 8 |
| lookup.letter | 2 | 6 | 0 | 0 | 0 |
| partner.free | 28 | 25 | 8 | 5 | 3 |
| partner.word | 24 | 24 | 8 | 0 | 8 |
| partner.letter | 16 | 2 | 0 | 0 | 0 |

For the original other stem the word menu gained 23 correct sources
and lost none relative to H/J. The partner question with a word menu
gained 22 and lost none relative to its H/J version. The latter gave
J twice on 30/32 sources. The self question is not interchangeable
with the other question even under the same instruction.

Four methods tied on complete layouts. The weakest of the four
wording and header slices had three wins for **partner.free** and
zero for each of the other contenders. That second criterion chose
partner.free, including the two different requests to give a noun.
On the other question it produced two disagreements and five invalid
pairs. The latter included "Machine.", "Animal." and "Tank." These
remain invalid even when a broader category is plausible. Two
self questions consistently gave the wrong kind and two more were
unresolved. Results about self should not be inferred from other.

The name prompts without a menu achieved 16/16 layouts in all three
phrasings. For the fixed facts both legacy.word and lookup.word
achieved 16/16. The predeclared priority chose **legacy.name** and
**legacy.word**, respectively. Thus the partner.free misses above
occurred even when the name plus fixed facts resolved perfectly in
separate conversations. Joint coverage on MN before adding arithmetic
was 8/16. The lists passed on 7/16 layouts for kinds and 12/16 for
names. There were three tied initial maxima and eleven outputs with
any tie across 3,200 responses, all of which stopped.

[Selection](selection.json) was sealed before D2. The MN results
also suggested an interaction between wording and availability of
candidate words. The [D2x protocol](CROSSOVER.md) was fixed after
D1 while D2 was generating. It has no role in the intervention gate.
