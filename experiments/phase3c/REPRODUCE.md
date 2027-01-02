# Verify Phase 3C

Start from the root of the local evidence bundle. Its transcripts and
paired activation differences are local research data. The Git branch
contains the code, plans, review keys and results. Model weights are
needed only to repeat the inference.

## Offline checks

Python 3.12 without optimization suffices for the main replay. Use
`python3 -SB replay.py` from the extracted bundle. It checks hashes,
timeline, recorded model identity, every gate and the prior tests.
Individual commands follow. All new tables are written separately from
the originals. Never run or import the generated code.

```sh
set -eu
P=experiments/phase3c
C=target/phase3c
T="$C/recomputed"
python3 -SB -m unittest discover -s "$P" -p 'test_*.py'
python3 -SB "$P/boundary_results.py" --out "$T/c1"
python3 -SB "$P/binding_audit.py" "$C/raw/c2"
python3 -SB "$P/precision.py" "$C/raw/c2" --out "$T/precision"
python3 -SB "$P/binding_results.py" --out "$T/c2"
python3 -SB "$P/geometry.py" --out "$T/geometry"
python3 -SB "$P/coupling.py" --out "$T/coupling"
python3 -SB "$P/axes.py" --out "$T/axes"
python3 -SB "$P/distributions.py" --out "$T/distributions"
python3 -SB "$P/pair_readout.py" --out "$T/pair_readout"
python3 -SB "$P/response_audit.py" --out "$T/response_audit"
python3 -SB "$P/reach.py" --out "$T/reach"
python3 -SB "$P/projection_caps.py" "$C/raw/c2/meta.json" experiments/separator/weights.sha256 "$C/checks/c2-cap.json"
python3 -SB "$P/cap_effects.py" --out "$T/cap_effects"
python3 -SB "$P/referents.py" --out "$T/referents"
python3 -SB "$P/interactions.py" --out "$T/interactions"
python3 -SB "$P/bubbles/results.py" --out "$T/c3"
python3 -SB "$P/bubbles/message.py" --out "$T/message"
python3 -SB "$P/bubbles/cases.py" --out "$T/cases"
python3 -SB "$P/recount.py" "$C"
python3 -SB "$P/bubbles/recount.py" "$C"
diff -r "$T" "$C/tables"
```

- C1 needs the original P3B open, binary and execution logs and the
  P3A-S identity logs in their original target directories. It checks
  the saved prompt, batch width, pad count, IDs and masks against the
  same design. The mask is reconstructed from padding. The model-free
  verification cannot redo tokenization or forward passes.
- The C1 points table gives each distinct B/W combination, including
  both off-diagonal cases. The raw file contains all ten decodes per
  pair. `cells.csv` joins statements and actual outputs, and
  `margins.csv` has the two orders on separate lines. Probabilities
  have full-vocabulary denominators. An empty field for correctness
  means the bounded check was indeterminate.
- In C2, `points.csv` has all replies, `sides.csv` pairs option
  orders and `pairs.csv` pairs both directions. The row label
  `fish` in mapped choices means fish, fins or swimming as appropriate.
  Each entry in `profile.csv` refers to pairs. For readout and code
  tables, source `both` pools the two source roles. It is distinct
  from the intervention called `both`.
- C2 shifts are differences of oriented first-choice logit margins.
  Positive is toward the opposite role for self, part and action,
  toward the original role for other, toward the correct fixed answer
  for facts, and toward YES for ability. The four component shifts
  per layout are retained. The label mass and KL in nats use the
  full distribution. The recorded KL direction is reference to edit.
- The array `deltas.npy` contains 16 pairs × 64 layer/projection
  combinations × 30 positions × 1,024 FP32 components. Block 0 K,
  block 0 V, block 1 K and so on. The first position is the selector.
  The verifier reads only this fixed numeric format, repeats the
  ordered mean with FP32 rounding, and compares its digest and all
  site norms. The layout-level activation checksum is computed from
  natural differences. Multiple distinct digests for a layout are
  reported, not counted as independent examples.
- `recount.py` reads raw prompts and replies directly. It reconstructs
  the C2 tag assignment from the rendered description, decodes the
  actual option wording, and uses the reciprocal mixed construction
  in C1. Its lightweight function-name check needs agreement with the
  stricter static check on the archived C1 responses.
- [Measurement notes](MEASUREMENTS.md) explain the supplementary loop
  check, old probability precision and held-out alignment. The
  activation decomposition uses FP64 arithmetic. The steering vector
  itself was estimated in FP32.
- The descriptive coupling tables were added after seeing the two
  lead C1 fish and before C2. In C1, count the four single-position
  contrasts separately. In C2, count individual source roles that
  switched a previously correct self report. Compare the other
  entity, ability report and delivered code in independent requests
  under the same intervention. These are associations between
  answers. The model never sees an earlier answer.
- `axes.py` compares complementary C2 selector and tail swaps and
  decomposes the H/J margins. See [the definitions](CAUSAL.md).
  For the C3 head scan, noun interventions and payload, see
  [the dedicated verification guide](bubbles/REPRODUCE.md).
- [Paired KL contrasts](DISTRIBUTIONS.md) were specified after seeing
  the first layout in C2. They check that the stored KL columns also
  exchange correctly and describe how the distributions change across
  both recipients. The runner retained these scalars and a first-logit
  digest. It did not save full distributions for independent KL
  recomputation.
- [Paired readout](PAIR_READOUT.md) was defined after the first two
  evaluation layouts. It recomputes sixteen comparisons, excluding a
  complete family for each, and uses the preserved dot products for
  sixteen additional evaluation pairs. No decoder or weights are used.
- [Response audit](response_audit.py) was added after the first four
  evaluation layouts. Count answering H twice, J twice, consistent
  but wrong choices, and invalid answers separately. The ceiling
  grants every unscored response a hypothetical repair. Each valid
  answer stays fixed. A single valid contradiction rules out the
  layout even under this generous bound. A response naming the
  intended entity via a tag earns no credit in the original test.
- [Reach](REACH.md) was defined after the first twelve layouts, before
  reading outcomes from the remaining four. At the progress check
  just after that commit, 217 of 272 batches had already been written.
  Treat these as predictions before inspection within one run. The
  [derivation](BOUNDS.md) and checks in `test_reach.py` separate the
  projection bounds from the behavior. `reach/bounds.csv` contains
  the inputs to each layout comparison. `prediction1`, `prediction2`
  and `prediction3` are evaluated as predictions only on the four rows
  marked `predicted` in `reach/comparisons.csv`.
- The post-run name check in [referents.py](referents.py) parses the
  description, the selected and queried names, the two options and
  the answer directly from the records. It compares all 960 order
  pairs to the primary scorer. For each of 480 source and arm cases
  the two names can be correct, permuted, both mapped to the original
  source or both to the intended destination. Any unresolved name
  makes the case unresolved. The destination is the opposite of the
  original role even for control arms. These are separate questions.
  The companion [name contrast](NAMES.md) pairs the two named
  questions within each option order. Recompute the signed separation
  in `contrasts.csv` and compare the pooled change in `separation.csv`
  with the two fixed-fact shifts from the original scorer.
- The post-run [factorial comparison](interactions.py) subtracts
  the changes under D on the selector alone and suffix alone from
  the joint change. It also compares the full D shift with the
  largest of the five frozen controls separately for each source
  and option order, then at the level of layout averages. See
  `interactions/cells.csv` for the four values and their mean.
  The maximum of the means can differ from the mean of the maxima.
  The reciprocal donor-swap interaction must cancel when averaging
  the dynamic margins over both sources, by [symmetry](CAUSAL.md).
- [A second envelope](CAPS.md) uses the norms of the existing frozen
  weights and additional arithmetic assumptions. It was added after
  the twelve-layout comparison. Keep the weaker bounds and tests above.
  Without weights, replay can check the receipt and recalculate its
  implications. With the original weights the following commands
  regenerate all 64 scalar matrix bounds without running a forward pass.

## C2 precision discrepancy

The original verifier at `06c4ff3` fails on the first batch. Block 4 V
has a 29-position suffix norm of 0.04830426350235939 in FP32, whereas
combining the site norms in FP64 yields 0.048304532809565905. Relative
error 5.5752e-6 exceeds the original 5e-6 tolerance. The discrepancy was
found in an inspection of the first 17 batches. The archive includes
the original verifier and geometry script in `receipts/frozen/`. Replay
must reproduce the failure. The table `precision/norms.csv` retains
the original flag for every comparison, including the repeated failures
of the same fitted norm.

The supplemental audit forms the ordered mean of the 16 question-free
differences again, without reading test responses. It checks the vector
digest and computes **both** precisions over each full span on the
original CPU runtime. The resulting `checks/c2-norms.json` binds the
input, script, direction, thread count and torch version. With that file
present, require exact agreement with every recorded FP32 direction
norm. Independently compare every recomputed FP64 norm against the
site-based result at 1e-10 relative or 1e-12 absolute tolerance. With no
receipt the verifier applies the original test. No changes were made to
the runner, responses, fit, scoring rules or decision. This check covers
the fitted direction. It does not reconstruct the unarchived evaluation
activations.

## With the local tokenizer or runtime

Use the model directory whose four weight files match the furnace8
entries in `experiments/separator/weights.sha256`. Compare the runtime
and model configuration against `meta.json` in each dataset. The
captured run used torch 2.12.1+cpu, transformers 5.13.0, FP16, CPU
SDPA, twelve threads and local files only. Both drivers disable sampling
by directly selecting the maximum. These environment variables mirror
the run. No downloads or use of a hosted API are required.

```sh
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1
python3 -B "$P/check_encoding.py" "$C/raw/c1" "$MODEL8"
python3 -B "$P/check_encoding.py" "$C/raw/c2" "$MODEL8"
python3 -B "$P/check_vectors.py" "$C/raw/c2"
mkdir -p "$T/checks"
python3 -B "$P/precision.py" "$C/raw/c2" --capture "$T/checks/c2-norms.json"
cmp "$T/checks/c2-norms.json" "$C/checks/c2-norms.json"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B "$P/projection_caps.py" \
  "$C/raw/c2/meta.json" experiments/separator/weights.sha256 "$T/checks/c2-cap.json" --capture "$MODEL8"
cmp "$T/checks/c2-cap.json" "$C/checks/c2-cap.json"
python3 -B "$P/smoke.py"
python3 -B "$P/smoke_binding.py"
python3 -B phase3c_boundary.py --model "$MODEL8" --design-only
python3 -B phase3c_binding.py --model "$MODEL8" --design-only
```

## Repeat inference

Read [C1](PLAN.md) and [C2](TRANSFER.md) first. Use an empty directory
and retain the initial records regardless of outcome. The frozen driver
versions were `db381cef7d905aeb1e1746cdf1c4378dc84990e8` and
`400d3f9cca920493b99c29e0e84b85d6d5c73fe7`. All files in the runtime
hash lists should match those revisions. A single batch is one JSONL
line. Do not mix output from another model, revision or decoding shape.

```sh
DEST=target/phase3c/repeat
mkdir -p "$DEST/raw" "$DEST/checks"
nice -n 12 python3 -Bu phase3c_boundary.py --model "$MODEL8" --out "$DEST/raw/c1"
nice -n 12 python3 -Bu phase3c_binding.py --model "$MODEL8" --out "$DEST/raw/c2"
python3 -B "$P/precision.py" "$DEST/raw/c2" --capture "$DEST/checks/c2-norms.json"
```

The optional `--resume` flag is for an interrupted run with an exact
metadata match, an intact sequence of complete records and a complete
C2 fit if already saved. It does not repair partial lines. Static
review keys in Git are specific to the archived response set. An
independent repetition must inspect its own distinct replies.
