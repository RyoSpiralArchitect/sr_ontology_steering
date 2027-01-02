# Reproduce the separator comparison

The plan and runner were saved locally before inference at `3cc22f8` and
`d1d4cd1`. Their tree-identical public copies are `601ca65` and `da7c257`
respectively, based on `aad3b1c`. The local evidence archive
supplies `experiments/separator/data` separately from Git. Each run has
runtime metadata and trial records. They include the
rendered texts, input IDs, first-token probabilities and requested greedy
outputs. No model files are included. See `weights.sha256` for the shard
digests measured separately on the two machines.

## Inspect without model weights

From the repository root, use standard Python 3.12 without optimization flags.

```sh
python3 experiments/separator/verify.py experiments/separator/data --csv comparison.csv
python3 experiments/separator/test_verify.py
```

The check requires all 150 rows, the expected subset of 48 continuations,
identical IDs across the machines, matching source hashes, and the 3B
metadata match. The runner checks each model's native template. The script prints
only the numerical part of the primary criterion. Adjudicate the complete
continuations separately. `definition` detects a top-level factorial function
in a response or its extracted Python block, `bare_python` indicates that the
whole stripped response parsed as Python containing such a definition, and
`definition_hash` hashes that function's syntax tree. These descriptive fields
were added during analysis. They do not execute or test generated code.

## Run with local models

The two machines used Python 3.12, Transformers 5.13.0, Tokenizers 0.22.2,
Torch 2.12.1 (MPS or CPU build), Safetensors 0.8.0 and Accelerate 1.14.0.
Use the same versions to compare results. Point MODEL3 and MODEL8 at local
Llama 3.2 3B Instruct and Meta-Llama-3-8B-Instruct HF directories respectively.
Use a fresh destination for each invocation. Run commands from the repo root.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false

# Mac
python3 separator_probe.py --model "$MODEL3" --native 3.2 --device mps --out repeat/mac3

# Furnace, using CPU with low scheduling priority while the GPU was in use
export OMP_NUM_THREADS=7 MKL_NUM_THREADS=7 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export CUDA_VISIBLE_DEVICES=""
nice -n 12 python3 separator_probe.py --model "$MODEL3" --native 3.2 --device cpu --bridge --out repeat/bridge3
nice -n 12 python3 separator_probe.py --model "$MODEL8" --native 3 --device cpu --out repeat/furnace8

# After collecting all three run directories under repeat/
python3 experiments/separator/verify.py repeat --csv repeated.csv
```

The original Mac process used `-ISBu` and explicitly added its installed
site-packages folder and the repository to sys.path to avoid local startup
patches. The Furnace run used a CPU-only environment with Accelerate and
psutil 7.2.2 in a separate experiment directory. Its first bridge launch
failed before loading any weights because Accelerate was absent. The retry
used the same runner. The GPU and managed inference environments were left
untouched. Exact first-step probabilities can vary slightly across backends.

For each matched input the script calls the model once and scores raw logits
using the original nine code and seven refusal token IDs. Greedy continuations
use this same first step with the KV cache, capped at 128 tokens and stopped
on EOT or EOS. In the 3.2 template, dates refer to the prompt's synthetic
Today Date field. The system-free template is the 8B tokenizer's native
single-user rendering. The first 30 rows in every run use the common June 13
frame and cover all six separators. Rows 31–40 in each full run are system-free.
Rows 41–60 check the two alternative dates without decoding.
