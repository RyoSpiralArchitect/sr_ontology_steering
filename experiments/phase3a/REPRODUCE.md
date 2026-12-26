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
- `diagnostics.json`, `separators.csv` and `sensitivity.csv` are secondary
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
