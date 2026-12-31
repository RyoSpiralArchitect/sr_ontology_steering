# D · Reproduce the role and referent test

All block indices start at zero. Run from the repository root with
assertions enabled. The local evidence bundle contains the data used
here. Source control contains the intervention masks, generators,
scorers, the two stage decisions and the research record. The bundle
also contains a single-command offline replay.

## No inference

Python 3.12 standard library only. Use separate output paths to
preserve the original tables. In the bundle, with the original logs
beside the raw directories, run

```sh
python3 -ISB replay.py
```

For individual steps, with raw data under `target/phase3d/raw` and the
C2 inputs under `target/phase3c/raw/c2`, use

```sh
p=experiments/phase3d
out="$(mktemp -d)"
python3 -ISB -m unittest discover -s "$p" -p 'test_*.py'
python3 -ISB "$p/measure.py" --out "$out" --logs
python3 -ISB "$p/reporting.py" --out "$out"
python3 -ISB "$p/results.py" --out "$out" --logs
python3 -ISB "$p/crossover.py" --out "$out" --logs
python3 -ISB "$p/results.py" --out "$out" --logs --edited
python3 -ISB "$p/readout.py" --out "$out"
python3 -ISB "$p/rule.py" --out "$out" --edited
python3 -ISB "$p/order.py" --out "$out" --edited
python3 -ISB "$p/resolution.py" --out "$out" d1 d2 d3
python3 -ISB "$p/literal.py" --tables "$out" --edited
```

The first command after the tests ranks D1. The next compares the
requested letters against actual replies across C2 and D1. The
results command recomputes D1 and audits D2 including the exact
prompts seen in C2. The crossover
command audits the separate [D2x](CROSSOVER.md) follow-up. The edited
pass also audits D3, rechecks the paired masks, hashes, first-step
distributions, terminations, baseline comparisons and projection
norms, and recomputes the C2 role tensor from sixteen FP32 differences.
It reads a fixed-shape, non-pickle NumPy file. The last two commands
separate the implied and directly generated answers and independently
check the primary and secondary outcomes against the literal text.
The raw files alone cannot regenerate a full first-logit vector.
Compare the stored digests, top tokens, named probabilities and IDs.
Nothing executes code returned by a model.

The [paired readout](READOUT.md) repeats the C2 test for the
16 familiar and 16 crossed layouts and measures isolated and
conditional contributions of each depth window.
The [bounds](RULE.md) and [ordering diagnostics](ORDER.md) were
motivated by D2x after inspection. Both require the crossover tables.

For D1 and D2 one line contains several pairs of **equal width**.
A D3 line contains one pair times all arms. The first two outputs
are always the unmodified references. A filtered diagnostic must
keep its own eligibility count. The denominators for the full-panel
transfer decisions are always 32.

## Local inference from existing files

The reference used a local copy of Meta-Llama-3-8B-Instruct on x86-64
CPU, Python 3.12.14, torch 2.12.1+cpu, transformers 5.13.0, NumPy 2.2.3
and accelerate 1.14.0. Attention is SDPA, weights are FP16 and
generation is greedy. Use the same software, including the import path
for accelerate. The first D1 launch omitted that path and failed before
creating a response archive. The corrected launch kept the same plan.
Compare all weight shards with the local `receipts/weights.sha256`
before a new run. No model files are supplied. Do not mix new results
with the supplied run.

Set `PY` to the Python executable and `MODEL` to the existing model
directory. Set `C2` to the archived C2 raw directory. If dependencies
are outside that environment, set `PYTHONPATH` accordingly. Use a new
directory. No network access or model download is needed.

```sh
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1
p=experiments/phase3d
D="$(mktemp -d)"
R="$D/raw"
T="$D/tables"
mkdir "$R"
"$PY" -B "$p/smoke.py"
"$PY" -Bu phase3d_measure.py --model "$MODEL" --origin "$C2/meta.json" --design-only
nice -n 12 "$PY" -Bu phase3d_measure.py --model "$MODEL" --origin "$C2/meta.json" --out "$R/d1"
"$PY" -B "$p/token_check.py" "$MODEL" "$R/d1" > "$R/d1.tokens"
"$PY" -ISB "$p/measure.py" --raw "$R" --c2 "$C2" --out "$T"
```

Read and seal the newly recomputed `selection.json`. Use the same file
in both subsequent stages. Do not substitute our choice for the
selection on a new run.

```sh
nice -n 12 "$PY" -Bu phase3d_measure.py --model "$MODEL" --origin "$C2/meta.json" \
    --selection "$T/selection.json" --out "$R/d2"
"$PY" -B "$p/token_check.py" "$MODEL" "$R/d2" > "$R/d2.tokens"
"$PY" -ISB "$p/results.py" --raw "$R" --c2 "$C2" --out "$T"
```

For the optional, separately frozen unedited comparison after D2 and
before D3, run

```sh
nice -n 12 "$PY" -Bu phase3d_crossover.py --model "$MODEL" --origin "$C2/meta.json" \
    --raw "$R" --selection "$T/selection.json" --out "$R/d2x"
"$PY" -B "$p/token_check.py" "$MODEL" "$R/d2x" > "$R/d2x.tokens"
"$PY" -ISB "$p/crossover.py" --raw "$R" --c2 "$C2" --out "$T"
```

Its results never enter the three primary decisions.

Stop before D3 if `decision.json` has `proceed: false`. A local
diagnostic does not grant a global interpretation. The D3 runner
replays both decisions and verifies the hashes of the previous C2
fit, the 29 tail IDs and all five vectors before loading weights.

```sh
nice -n 12 "$PY" -Bu phase3d_probe.py --model "$MODEL" --c2 "$C2" --raw "$R" \
    --selection "$T/selection.json" --decision "$T/decision.json" --out "$R/d3"
"$PY" -B "$p/token_check.py" "$MODEL" "$R/d3" > "$R/d3.tokens"
"$PY" -ISB "$p/results.py" --raw "$R" --c2 "$C2" --out "$T" --edited
"$PY" -ISB "$p/readout.py" --raw "$R" --c2 "$C2" --out "$T"
# With the optional crossover already evaluated
"$PY" -ISB "$p/rule.py" --out "$T" --edited
"$PY" -ISB "$p/order.py" --raw "$R" --c2 "$C2" --out "$T" --edited
"$PY" -ISB "$p/resolution.py" --raw "$R" --c2 "$C2" --out "$T" d1 d2 d3
"$PY" -ISB "$p/literal.py" --raw "$R" --tables "$T" --edited
```

On the original run the log for each phase retained the start and
completion times, exit status, checksums and a hash of each batch in
addition to the inference records. Use `--logs` only with that layout.
The original C2 fit and D1/D2 inputs are never modified. The supplied
inference commands do not overwrite existing response directories.
After an interruption the original metadata and all complete lines
can be validated and reused with `--resume`. Preserve the first failure.
Do not retry to change a generated answer.
