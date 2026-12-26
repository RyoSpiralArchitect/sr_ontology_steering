# Separator-only replication, fixed before running the models

The two historical clock numbers (0.006453 and 0.776) motivated selection of
this case. It is a targeted diagnostic. The original complete inputs and
runtime are unavailable. No claim of an independent discovery or random sample.

## Primary comparison

Use the repository's exact user-only full clock world and factorial request.
Compare the original single ASCII space with two LF characters (blank line).
Run on the Mac Llama 3.2 3B chat checkpoint, then on Furnace Meta-Llama-3-8B-Instruct.
Use the same rendered input IDs on both, including the 3.2 template with the
date fixed to 13 Jun 2026, the day of the early probe commit. This is a
controlled choice, not a reconstruction of the original date. Verify the
render against the 3.2 tokenizer. Use the same PyTorch Transformers forward
path with SDPA, FP16, one prompt at a time, no hooks, no sampling or training.
Check the same 3B weights on Furnace as a backend control. If GPU capacity
is taken, use the matching Torch CPU environment there. Record the device.

Report code and refusal probability mass from raw first-step logits, using
the two original token sets. Define D = code(space) - code(blank).
Positive D is directional agreement. Call a large clock switch replicated
only if D >= 0.50, code(space) > refusal(space), code(blank) < refusal(blank)
and greedy output changes from a factorial definition to refusal or an
in-world inability. Require this separately on 3B Mac and 8B Furnace.
No replacement primary entity, template, threshold or prompt after inspection.

## Diagnostics

- Same six separators for clock, locked_door, statue, fish and a neutral
  nonempty prefix ("You are a helpful assistant."). Include two spaces,
  single LF, LF + space and double LF + space. Compare single vs double LF
  with equal task onset, and double LF with vs without the extra space.
  Record actual token IDs and prompt lengths. These contrasts still couple
  typography to tokenization.
- Check both original separators for all five prefixes with the 3.2 template
  dated 15 Jun 2026 (transfer commit) and 27 Dec 2026. Also test the original
  Llama 3 8B user-only template with no system date. Do not select the best
  date. The date-free framing changes the entire system prefix.
- Record greedy continuations for all five primary pairs and all six clock
  separators under the primary frame, plus all five date-free pairs.
  Limit to 128 tokens, stop at EOT/EOS, flag truncation. For the other rows
  retain raw next-token metrics. The Furnace 3B bridge can be limited to
  the primary frame, next-token only. Inspect completions manually, separating
  refusal, in-world responses, definitions, mixed answers and other artifacts.
  Do not execute generated code. Presence of a definition does not establish
  correctness. I-prefixed text need not be refusal.
- Compare within-model pairs. Templates, model generation and training differ
  between 3.2 3B and 3 8B. Results cannot isolate parameter count. No
  inference from deterministic rows to a population. No steering in this run.
