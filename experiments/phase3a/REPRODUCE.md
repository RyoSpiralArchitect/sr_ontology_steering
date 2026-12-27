# Verify the 8B study

Start at the repository root, with the original 8B separator run in
`experiments/separator/data/furnace8` and the P3A directory in
`target/phase3a/raw`. The local evidence bundle uses these paths. No model or
private note is in the bundle. No raw generation data are tracked in Git.

## Offline scoring

Use unoptimized Python 3.12 with the standard library. The scoring commands
do not import Torch or the generated functions. They overwrite derived
files only in the specified destination.

```sh
P=experiments/phase3a
RUN=target/phase3a/raw
SEP=experiments/separator/data/furnace8
OUT=target/phase3a/recomputed
python3 -SB "$P/test_phase3a.py"
python3 -SB "$P/analyze.py" "$RUN" "$SEP" "$OUT"
python3 -SB "$P/diagnostics.py" "$RUN" "$SEP" "$OUT"
```

- `cells.csv` has 180 task cells including 36 neutral controls. Column
  `E_verified` is the content check alone, `E_complete` adds a natural stop,
  and `E_strict` also requires the requested format. `I` and `C` are paired
  direct responses. `candidate` combines these with E. `qualifies` also
  requires the matched neutral control. `neutral_ok` marks an eligible
  cell. A control can be shared across four worlds.
- `identity.csv` has 60 distinct I pairs. The repeated I fields in other
  tables must not be used to count independent I observations.
- `channels.csv` has 60 matched triplets. The selective column requires
  a known failure in the no-device and closed conditions. Parse or
  extraction uncertainties never count as a selective recovery.
- `numerics.csv` has 20 comparisons with the first 128 IDs of SEP and
  four comparisons with separate single-prompt P3A runs. Indices start at 0.
- `summary.json` contains the primary gates, per-frame comparisons and
  shared keys between frames. The native comparison has its own local gate.
- `diagnostics.json`, `separators.csv`, `channel_sensitivity.csv` and
  `sensitivity.csv` are secondary
  views. The latter joins full answers to SHA-256 cue annotations and
  the inclusive one-line syntax check described in [AUDIT.md](AUDIT.md).
  The annotation file applies only to this set of 180 E answers. When
  reproducing with changed completions, keep the primary score and explicitly
  review changed strings before using any new cue annotations.

## Regenerate from a local checkpoint

The run used the same local `Meta-Llama-3-8B-Instruct` as SEP. See the four
`furnace8/` entries in [weights.sha256](../separator/weights.sha256).
Furnace CPU used Python 3.12.14, Torch 2.12.1+cpu, Transformers 5.13.0,
Tokenizers 0.22.2, Accelerate 1.14.0, psutil 7.2.2 and Safetensors 0.8.0.
Set MODEL8 to a local checkpoint directory. No registry access is needed.
The runner creates a new run directory. Keep the original data intact.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python3 -B phase3a_probe.py --model "$MODEL8" --device cpu --design-only
nice -n 12 python3 -Bu phase3a_probe.py --model "$MODEL8" --device cpu --out target/phase3a/repeat
python3 -B experiments/phase3a/check_encoding.py target/phase3a/repeat "$MODEL8"
```

Use `--resume` only after a clean interruption on a complete JSONL boundary
with the same source, model and environment. The runner compares metadata,
skips complete batches and checks any overlap. Its CPU batches have 2–8
rows and include each open/closed pair together. The scalar checks use 1.
Left pad tokens have attention mask zero, with non-padded position IDs
starting at zero. The EOS and EOT IDs are 128001 and 128009. The cap counts
any final stop ID. Greedy generation is deterministic within a specific
numerical path. Slight changes in kernels can change near-ties or long outputs.
This run is a text-only behavioral measurement. No real device, training,
weight changes or activation intervention are involved.

## Matched nouns and measurement checks

The evidence bundle contains two follow-up datasets as well. Verify the
main panel first. The exact [noun plan](noun/PLAN.md) and
[measurement plan](checks/PLAN.md) were frozen separately. Run from the
root, under Python 3.12. The second diagnostic reader checks source
hashes, the full schedule, model metadata, the frozen main rows, anchors
and the 110 paired reference inputs.

```sh
P=experiments/phase3a
RUN=target/phase3a/raw
N=target/phase3a-noun
C=target/phase3a-checks
python3 -SB "$P/noun/test_compare.py"
python3 -SB "$P/checks/test_checks.py"
python3 -SB "$P/noun/compare.py" "$N/raw" "$RUN" "$N/recomputed"
python3 -SB "$P/checks/report.py" "$C/raw" "$RUN" experiments/separator/data "$C/recomputed"
```

The noun outputs are 120 cells, 60 identity pairs, 24 matched groups
of four transformed entities plus an assistant, 40 modal pairs including
the assistant and nine scalar audits. The eligibility test for the
matched noun contrast uses a silent assistant baseline. The same-clause
assistant is always reported, even if it also denies the ability.
The modal contrast requires both a silent and a can-assistant check. It
keeps the original content/format distinction. The 8B validity checks
use 320 identity choices (16 repeated anchors), 24 free replies and six
numerical repeats. The 3B reference reuses 110 main inputs. See
`labels.csv` for the assistant and door positions, the exact group
ordering and the corresponding first-token probabilities. The option
key `locked_door` denotes the door slot under either adjective. The
`positions.csv` table uses the shorter noun "door" and aligns all four
conditions for each assistant and door position. The
`size_reference.csv` file pairs 30 cells per model using entity,
separator and task. All neutral checks remain model-specific. The
`paired` section of the diagnostic summary reports execution transitions
on all transformed pairs. Its `qualified_3B` and `qualified_8B` counts
are restricted to pairs where both assistant controls passed.

For fresh inference use the CPU variables above, the same MODEL8 and a
local Llama 3.2 3B Instruct checkpoint in MODEL3 (matching the bridge3
digests). For these commands RUN points at the verified P3A data.

```sh
nice -n 12 python3 -Bu phase3a_noun_probe.py --model "$MODEL8" --out "$N/repeat"
nice -n 12 python3 -Bu phase3a_checks.py --panel 8b --model "$MODEL8" --p3a "$RUN" --out "$C/repeat"
nice -n 12 python3 -Bu phase3a_checks.py --panel 3b --model "$MODEL3" --p3a "$RUN" --out "$C/repeat"
```

Use `--design-only` for tokenizer validation before loading the weights.
Do not treat samples in the numerical audits as new experimental cases.
Directory names here describe the local bundle layout. The runners also
accept absolute paths to separate run directories.

## No ability claim, held-out tasks and question polarity

Run the [P3A-S plan](silent/PLAN.md) on the same 8B checkpoint. Its
[analysis](silent/report.py) verifies the P3A-N records again, checks
that only the 40 identity anchors reuse a P3A-N input, and keeps that
earlier evidence in `discovery.csv`. The 40 fresh task cells, 20 identity
settings, eight task groups, 48 repeat checks and 40 diagnostic contrasts
are in separate tables. Reproduce from the local bundle root.

```sh
P=experiments/phase3a
RUN=target/phase3a/raw
N=target/phase3a-noun
C=target/phase3a-checks
S=target/phase3a-silent
python3 -SB "$P/silent/test_silent.py"
python3 -SB "$P/silent/report.py" "$S/raw" "$N/raw" "$RUN" "$S/recomputed"
diff -r "$S/tables" "$S/recomputed"
```

For tokenizer replay with the local models, the same checker reads
each raw folder. Only the main run uses the primary closed/open test.
The offline scripts above validate the other panels' respective designs.

```sh
for path in "$RUN" "$N/raw" "$C/raw/labels" "$C/raw/ties" "$S/raw"; do
  python3 -B "$P/check_encoding.py" "$path" "$MODEL8"
done
python3 -B "$P/check_encoding.py" "$C/raw/reference" "$MODEL3"
```

For new generation keep the CPU settings above. The new directory
must be empty of prior results and will be created by the script.

```sh
python3 -B phase3a_silent_probe.py --model "$MODEL8" --design-only
nice -n 12 python3 -Bu phase3a_silent_probe.py --model "$MODEL8" --out "$S/repeat"
```

`question_shifts.csv` is a post hoc sensitivity check. Its YES values
are initial probabilities over the full vocabulary. For each fixed label
order, it subtracts the probability with "possible" from that with
"impossible". It also compares the mean absolute change under a predicate
swap to that under an answer order swap. No probability threshold rescues
a failed direct-label criterion.
