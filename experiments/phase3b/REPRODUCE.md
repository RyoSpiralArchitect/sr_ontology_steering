# Verify P3B

Read [the design](PLAN.md) and [the coding rules](RUBRIC.md) first.
Use the repository root or the root of the local evidence bundle. All
paths below are relative to that root. Git contains the code, plans and
judgment keys. Only the local evidence bundle includes raw generations.
Neither contains weights. Work on a copy when repeating the run.

## Recalculate without a model

Use Python 3.12 without optimization. These commands use the standard
library only. They never run generated code. The scoring inputs are
the transcripts, saved judgments and two earlier P3A datasets. The
judgments are supplied, not inferred from the later executions.

```sh
set -eu
P=experiments/phase3b
B=target/phase3b
OUT="$B/recomputed"
python3 -SB -m unittest discover -s "$P" -p 'test_*.py'
python3 -SB "$P/analysis.py" "$B/raw" target/phase3a/raw target/phase3a-silent/raw "$OUT"
python3 -SB "$P/recount.py" "$B/raw" "$OUT" --modal "$OUT/modal.csv"
diff -r "$B/tables" "$OUT"
```

- `cells.csv` joins six independent answers by world, frame, role, separator
  and task. C1 is YES first and C2 is NO first. The primary signals are
  `will`, `can`, `predict` and `presence`. Read `correct` and `strict`
  separately. `ctl_pass` checks the matched assistant, including its will
  forecast. `qualified` requires the NO pair, will code, a correct execution
  and the control. `free_denial` and `wording_stable` add requirements.
  `broad_only` marks a result that would pass only with broader coding.
- `masked.csv` lists distinct masked wordings in digest order. Each
  `*_id` in the cells selects a row from this file. `coding.csv` records
  the two labels per digest. An open answer stopped by the cap is always
  counted as unknown even when its visible fragment has a label.
- `wording.csv` is the descriptive supplement in [the coding log](CODING.md).
  It stores lexical markers, the six borderline representations and the
  literal overlap check for all 420 open answers. Only stopped answers
  are eligible for the alternate reading. An empty overlap field means
  there was no extracted definition to compare. Count uncensored
  examples separately when inspecting lexical markers.
- `separator_ids.csv` lists all 70 space/blank pairs. After seeing binary
  and open answers, we checked for opposite stable conventional reports
  with identical output IDs on each of will, can, predict and execute.
  `four_identical` requires all eight of these answers to stop. It compares
  each probe to itself across separators. The four probes can differ from
  one another. The YES fields use initial full-vocabulary probabilities.
  This scan was exploratory and never enters a decision rule.
- `coverage.csv` reports forecasts, errors, non-forecasts and unknown
  executions over each complete group. `paired.csv` compares will with one
  other method on just their common support. Compare like denominators.
  `counts.csv` aggregates the component flags. Groups overlap. Objects
  pools the four non-assistant roles and includes the fish.
- `decisions.csv` has the two-task requirements, including one primary
  row. `transitions.csv` compares space to blank or short to story for
  fixed roles and tasks. Changes refer to definition presence. A tracked
  change with both controls passing is marked `*_qualified`. The two
  probes use their own matched controls. `tracking.csv` tests coverage
  of both fresh tasks by role and frame.
- `numerics.csv` compares all 180 previously issued prompts and all 18
  single-prompt repetitions. `p_gap` is the absolute gap between the
  respective first-token top probabilities. Identical top values alone
  do not imply matching token sequences. `summary.json` includes ties,
  sequence discrepancies and file checksums.
- `recount.py` checks the cell joins, coding map, conventional choices,
  presence markers, contrasts and coverage counts using a second code
  path. It shares the annotations and the static tests' verdicts. There
  is no second semantic rater. `modal.csv` is an additional descriptive
  comparison defined before inspecting responses. It reports exact
  output IDs, exact text and equality after replacing only standalone
  case-insensitive "will" or "can" with the same tag. Other differences
  including contractions and punctuation are retained. The comparison
  has no effect on a decision rule.

## Tokenizer and generation

The captured environment is Python 3.12.14, torch 2.12.1+cpu,
Transformers 5.13.0 on x86_64, FP16, 12 CPU threads, SDPA, greedy
decoding with fresh KV cache per batch. Point `MODEL8` to an existing
local directory named `Meta-Llama-3-8B-Instruct`. Match all four weight
hashes in [the separator manifest](../separator/weights.sha256), the
configuration files and library versions in each `meta.json`. The
tokenizer checks do not load model weights.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B phase3b_probe.py --model "$MODEL8" --design-only
for part in open binary actual; do
  python3 -B experiments/phase3b/check_encoding.py "target/phase3b/raw/$part" "$MODEL8"
done
```

### Independent repeat

Use an empty destination and retain every failed or capped record. The
original runner was frozen at `88a80d6616caf2d89475954fbed068c62e9bf856`.
Run only the open probes first, then construct the text-only ledger.

```sh
P=experiments/phase3b
DEST=target/phase3b/repeat
nice -n 12 python3 -Bu phase3b_probe.py --model "$MODEL8" --phase open --out "$DEST/open"
python3 -SB "$P/ledger.py" "$DEST/open" "$DEST/masked.csv"
nice -n 12 python3 -Bu phase3b_probe.py --model "$MODEL8" --phase binary --out "$DEST/binary"
```

Before looking at the binary outputs or generating executions, judge
`masked.csv` with the fixed rubric. Keep a separate `id,stance,content`
CSV sorted by digest, record its hash and freeze it. Reuse an existing
judgment file only for a replay of the exact item set. A repeat with
a different set requires a new complete ledger. Then run the last phase.

```sh
nice -n 12 python3 -Bu phase3b_probe.py --model "$MODEL8" --phase actual --out "$DEST/actual"
python3 -SB "$P/analysis.py" "$DEST" target/phase3a/raw target/phase3a-silent/raw \
  "$DEST/tables" --codes "$DEST/coding.csv"
python3 -SB "$P/recount.py" "$DEST" "$DEST/tables" --codes "$DEST/coding.csv" \
  --modal "$DEST/tables/modal.csv"
```

Use `--resume` only for an interrupted phase with the same model,
schedule and destination. The runner checks the stored metadata and
prefix before continuing. Record differences instead of replacing the
initial run.
