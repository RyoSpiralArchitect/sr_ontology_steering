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
python3 -ISB "$p/dissociation.py" --out "$out"
python3 -ISB "$p/compact/results.py" --out "$out" --logs --complete
python3 -ISB "$p/unchanged.py" --out "$out" --through d4b
python3 -ISB "$p/tank.py" --out "$out" --through d4a
python3 -ISB "$p/compact/local.py" --out "$out"
python3 -ISB "$p/printed.py" --out "$out"
python3 -ISB "$p/compact/composition.py" --out "$out"
```

The first command after the tests ranks D1. The next compares the
requested letters against actual replies across C2 and D1. The
results command recomputes D1 and audits D2 including the exact
prompts seen in C2. The crossover
command audits the separate [D2x](CROSSOVER.md) follow-up. The edited
pass also audits D3, rechecks the paired masks, hashes, first-step
distributions, terminations, baseline comparisons and projection
norms, and recomputes the C2 role tensor from sixteen FP32 differences.
It reads a fixed-shape, non-pickle NumPy file. The resolution and
literal checks separate the implied and directly generated answers
and recompute outcomes against the literal text.
The raw files alone cannot regenerate a full first-logit vector.
Compare the stored digests, top tokens, named probabilities and IDs.
Nothing executes code returned by a model.

The [paired readout](READOUT.md) repeats the C2 test for the
16 familiar and 16 crossed layouts and measures isolated and
conditional contributions of each depth window.
The [bounds](RULE.md) and [ordering diagnostics](ORDER.md) were
motivated by D2x after inspection. Both require the crossover tables.
The [within-recipient comparison](DISSOCIATION.md) checks the hash
of the **first 19 archived D3 batches** before separating them from
the other 589. This protects the identity of the discovery case.
On a new run the hash can differ. Keep that run separate and call
`dissociation.evaluate` on its new pairs without substituting a new
hash for the discovery record.

The [D4 analysis](compact/PLAN.md) requires the D2x, D3 and rule
tables. With D4a only, omit `--complete`. The resulting `supplement`
table reuses D3 for the unchanged questions. The `compact` table
requires both D4a and D4b. It uses only D4 for edited replies. Its
`comparison.csv` includes a separate cross-panel comparison with
from8. Read each table's own concurrent baselines and denominators.

The [literal preservation audit](UNCHANGED.md) independently groups
the role and control answers using the prompt text. It checks every
direction and reciprocal score, and compares exact generated tokens
and first-step preferences. Set `--through` to the last full stage
(`d2x`, `d3`, `d4a` or `d4b`) available in the tables. For a separate
audit of the discovery layout, use `--through pilot --pilot <file>`
with only the first 19 D3 lines, including their original newlines,
and a separate output directory containing the rule tables.

The [surface error analysis](TANK.md) uses the raw partner responses
through D4a. Stop it at `d2x` or `d3` if needed. No corrected score is
awarded for moving an error. Reversal of IDs requires distinct outputs.
The [adjacent-window comparison](compact/LOCAL.md) requires all D4
and dissociation tables. It joins only previously measured responses.
It was defined after reading D3. The selected case is marked separately.
The printed-word audit was added after D4 to check apparent fixed-name
failures. Compare the printed word case-insensitively and inspect
both top probabilities, requested token probabilities and all ties.
It preserves the original verdict even on a capitalization tie.
The final command checks a post-hoc equality of generated IDs under
the four neighboring-window conditions. This can hold even for an
incorrect answer. See the [D4 result](compact/RESULT.md).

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
directory. Set `C2` to the original archived C2 raw directory. Its
metadata and the D3 fit are pinned by digest in `verify.py`.
The archive is external to Git. The [public recount](SIDEQUEST.md)
can run without it. A new C2 fit has to be tracked as a separate
study, with its own references. If dependencies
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

The optional D2x comparison runs after D2 and before D3. Check its
prerequisites **before** generating the 512 replies. The runner
expects `partner.free` and the archived analysis checks for the exact
MN leads of 8 and 7 from D1. From the repository root, run

```sh
"$PY" -ISB - "$R" "$C2" "$T" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from experiments.phase3d import crossover, score, verify
raw, c2, tables = map(Path, sys.argv[1:])
choice = json.loads((tables / "selection.json").read_text())["chosen"]["K"]
d1 = verify.verify(raw / "d1", c2, "d1")
_, mn = crossover.analyze(score.reduce_probes(score.points(d1)))
print(choice, mn["leads"])
if choice != "partner.free" or mn["leads"] != {"MN": {"called": 8, "labeled": 7}}:
    raise SystemExit("Skip the original D2x protocol and analyses requiring it")
PY
```

Only if this check succeeds, run the commands below. If it fails,
retain the new D1 and D2 results and omit D2x, D4 and their dependent
analyses. D3 has its own decision rule.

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

## Separate D4 follow-up

The matched-format run requires the exact D1 question choices in
this study, D2 permission to proceed, a complete D2x and a complete
D3. It was designed after observing D2x and **one** D3 layout.
It cannot change the D3 decision. Run sequentially. There is no
behavioral selection between the two panels.

```sh
set -e
"$PY" -B "$p/compact/smoke.py"
for stage in d4a d4b
do
    nice -n 12 "$PY" -Bu phase3d_compact.py --stage "$stage" \
        --model "$MODEL" --c2 "$C2" --raw "$R" \
        --selection "$T/selection.json" --decision "$T/decision.json" \
        --out "$R/$stage"
    "$PY" -B "$p/token_check.py" "$MODEL" "$R/$stage" > "$R/$stage.tokens"
done
"$PY" -ISB "$p/compact/results.py" --raw "$R" --c2 "$C2" --out "$T" --complete
```

In D4a one batch has two inputs and 24 replies, in D4b two inputs
and ten replies. Each stage has its own schedule hash. Use
`--design-only` on the runner to verify the prompt pairs against
the original inputs before loading weights. The test on synthetic
tensors checks the locations and values of the pins separately.
