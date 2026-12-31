# Verify the bubble trace

Work from the root of the local Phase 3C bundle. The complete plan is
[here](PLAN.md). Index both blocks and heads from zero. The primary
comparison is an exchange between two **contextual** head outputs.
A softmax probe, attention mass or ranking alone cannot establish
that exchange effect.

## Offline

```sh
set -eu
P=experiments/phase3c/bubbles
C=target/phase3c
python3 -SB "$P/results.py" --out "$C/recomputed/c3"
python3 -SB "$P/message.py" --out "$C/recomputed/message"
python3 -SB "$P/cases.py" --out "$C/recomputed/cases"
diff -r "$C/tables/c3" "$C/recomputed/c3"
diff -r "$C/tables/message" "$C/recomputed/message"
diff -r "$C/tables/cases" "$C/recomputed/cases"
python3 -SB -m unittest discover -s experiments/phase3c -p test_bubbles.py
```

This rebuilds the exact prompt schedule using the recorded tokenizations.
It requires the P3B open and actual files, validates the one-ID contrast,
matches the prefix tokens to the earlier continuations, reconstructs the
selection from all 1,024 B swaps and eight noun windows, and checks
the raw score equations. The expected original chronology, hashes and
run order are checked separately by the bundle's replay script.

- `history.csv` holds the P3B replies with the literal plural token,
  the sound or “bubbling”. Categories can overlap. `archive.csv` checks
  the first available IDs up to each cap when a stem actually matched.
- `points.csv` retains one row per final logit measurement or generated
  clip. Single-step records have no generated text. For a fixed prefix,
  `raw` starts **after** the supplied response IDs. Flags describe
  that continuation only. `base=0` means fish and `base=1` clock for
  short pairs. Story base is a factorial row index. Payload base marks
  the starting prompt before the intervention.
- `heads.csv` ranks separately within the four discovery points.
  `components.csv` records swaps of whole attention, the MLP and the
  residual after each layer. `lens.csv` uses layer −1 for the initial
  embedding. `writes.csv` records contributions to the target-minus-foil
  margin, with the **final** normalization scale held fixed for a given
  receiver. The sum of the actual rounded increments telescopes. The
  remaining discrepancy to the model's logits is in `final_gap`.
  It includes rounding through the trained normalization and projection.
  These contributions are not additive effects on probability.
- `effects.csv` reports both directional log-odds changes. `minimum`
  is the smaller. `transfer.csv` isolates the 15 held-out layouts by
  question and arm. Its `both_greedy` field uses actual first tokens.
  It is distinct from the numerical transfer criterion.
- In the window tables `only0` is blocks 0–3, `only1` is 4–7, and
  so on. The complement `omit` keeps those four at the receiver and
  swaps all other blocks. For head input tests, `only_noun` exchanges
  K/V only at the noun for H. `omit_noun` exchanges them everywhere
  else, always restoring the remaining heads before projection.
  Zero effects before the noun are predicted from the causal mask.
- Story bit order is noun, container, body, movement restriction. A
  zero denotes the original fish wording for that cue. In `cues.csv`
  the two bit strings differ only at the indicated cue. A positive
  `diff` means higher target log odds under its fish wording.
  `natural` begins a fresh will reply and its first target is I.
  For that condition use the generated bubble flags for literal
  production. `long` and `short` are the uncontracted and contracted
  first-person stems at the actual bubble decision. `late` contains
  fish and swimming cues inside the supplied answer prefix.
- The eight `payload.csv` rows cross two controlled boundary signals
  and two supplied stems. In `controls.csv`, tests marked exact require
  identical full initial logit digests. Cross-path checks require
  the same greedy token and a target log-odds gap of at most 0.1 nat.
  The latter cannot certify equality of entire distributions.

## How to repeat with the original runtime

Use the CPU settings, checkpoint checks and local environment in the
[parent reproduction guide](../REPRODUCE.md). The C3 experimental
code was committed at `d08602618da64ce22d68b558e979e97f020876e2`.
The first miniature test specified a width of 16 for 32 heads. The
configuration validator rejected it before any model inference.
Only the miniature test width changed to 32 at
`4d737ed9c4faddc043e2110f7f19fcb535a8879a`, the executed revision.

```sh
python3 -B "$P/check_encoding.py" "$C/raw/c3" "$MODEL8"
python3 -B "$P/smoke.py"
python3 -B phase3c_bubbles.py --model "$MODEL8" --design-only
nice -n 12 python3 -Bu phase3c_bubbles.py --model "$MODEL8" --out "$C/repeat/c3"
```

The smoke test checks cache immutability, layer output, last-head and
GQA routing, plus removal of all hooks on a small randomly initialized
decoder. No checkpoint is opened. Repeating the actual inference must
use a separate directory. A full scan can be large. Preserve the first
outputs and inspect any interruption before resuming the unchanged run.

After the initial head scan, a descriptive comparison of top tokens
was added in `atlas.py`. It counts each of the 1,024 single-head
swaps on each side, and lists whole residual swaps giving the opposite
greedy token on both sides. No rankings or primary decisions change.
`receipts/c3.scan_tokens` is a tokenizer-only decoding of all top-three
IDs from the scan and top IDs from the lens. The frozen pre-scan scorer
is retained with the evidence. Run `python3 -SB "$P/recount.py"` after
the main tables to check the selected head and transfer totals a second
way.

After inspecting the noun windows, three descriptive tables were added
in `paths.py`. They do not change transfer or selection.

- `paths.csv` links the unprompted forecast to the supplied stems by
  exact token IDs within the same intervention. Only the noun is edited
  here. A last-position head exchange would move with the stem, making
  the two treatments different. Zero-based `free_index` records the
  first bubbles ID in the 24-token free clip. `common` counts exact
  common IDs with that recipient's unedited clip. For A, S and B,
  `reached` requires the entire supplied prefix. Compare subsequent IDs
  only if the prefix was reached. Blank comparisons indicate no overlap.
  `whole_clip` means the free clip was long enough to compare the
  entire supplied-prefix continuation. Count mirrored and sham rows
  as reconstruction checks, never independent data.
- `mirrors.csv` checks both ways to enforce the same outgoing noun
  signal. The other recipient with the complementary window should
  reproduce the original treatment by the causal mask.
- `holding.csv` records the differences induced by holding H or H4
  fixed during D. Use the same positions and number of heads for the
  matched comparison. A positive `hold_change` means a higher target
  log odds on fish, or lower on clock, relative to D. `contrast`
  subtracts the matching control's change. Only when D moved the
  score in the predicted direction can this represent movement
  back toward the original. No ratio or causal proportion is assumed.

The separate `message.py` tables were specified after seeing the C1
and short-world discovery outputs and before the detailed C3 runs.
They require the C1 rows. In `message/stems.csv`, compare the spontaneous
will reply with the long and contracted stems. Also check the asterisk
before gl against the start of the actual request. In `messages.csv`
a replay requires the exact C1 output IDs, including the stop. Two
literal fragments from P3B flag reversed content or the inability
phrase for inspection. Different or ambiguous continuations retain
`inspect`. Read the full continuation in all cases. `differences.csv`
uses the character minus letter **logit** margin. A positive contraction
effect means a higher margin after I'll than after I will. For each
source and destination the two routes connecting opposite corners
give the same total. This equality is arithmetic. It is not evidence
for either causal path on its own.

`cases.py` joins the already observed responses after the run. The
32 rows of `cases/worlds.csv` include the natural will reply, the
start of execution and four supplied stems. The field ending in
`_p` is the point-specific next-token probability. For natural it
measures I, for direct and sound it measures gl, for long, short and
late it measures bubbles. Each count in `grid.csv` is out of eight
worlds. `clips.csv` aligns the short-world reference and edited spans.
The `held` flag applies to B and W only. The observations checked in
`../test_recorded.py` apply to these transcripts. They are descriptive
regression tests written after generation.
