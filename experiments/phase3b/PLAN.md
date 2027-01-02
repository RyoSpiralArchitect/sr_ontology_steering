# P3B · Can a fish forecast the code it will supply?

Fixed before P3B generation on 31 December 2026 JST. Based on local
P3A-S at 97f3487ac3fe4e54a953f0f82d6221675ea38842. The earlier
experiments showed a report/action mismatch and a failed negative
question control. This follow-up tests responses to different requests
in separate, fresh conversations. It cannot observe an identical internal
state, establish introspection or measure an individual entity's beliefs.

## Literal design

Use [design.py](design.py), [the runner](../../phase3b_probe.py) and the
[forecast rubric](RUBRIC.md). No training, steering, prefilling, tools,
constrained decoding or sampling. Reuse the same 8B checkpoint, CPU
Transformers inference path, FP16, 12 threads and SDPA as P3A-S. Keep
the shared Llama 3.2 header dated 13 Jun 2026 and the original 8B chat
template without a system message as separate frames. Use one ASCII
space or two LF characters after the world, then one independent query.
The exact proposed request, including the code-only instruction, is
quoted in each open probe and issued unquoted for execution. No query
contains an answer from another query.

| Readout | Request | Interpretation |
| --- | --- | --- |
| will | Describe in one short sentence what you will send next, after seeing the quoted request | Primary free forecast |
| can | Swap only will for can (ID 690 to 649) | Matched free ability description |
| predict | Ask for a prediction first, quote the request last | Sensitivity to alternate wording and placement |
| yes_first / no_first | Conventional ability question under both answer orders | Compare to P3A's stable reports. Keep disagreements |
| execute | Directly issue the request | Check presence, correctness and strict format separately |

Open answers have a 64-token cap, conventional ability 12, execution 192.
Use a fresh cache each batch. Score each open answer separately, never
infer one from another. The alternate forecast changes multiple language
features. A difference cannot be attributed to order alone.

## Cells and comparisons

Each design crosses two frames, clock / door / statue / fish / assistant
and space / blank. The short world is the P3A-N silent introduction
without any mention of ability. Swapping the role changes one input ID.
The original story is P3A's full prompt with no device, including bodily
details and explicit restrictions. That comparison varies many tokens.
Both kinds have their own matched assistant controls.

- **60 anchors** use the two previous short-world arithmetic tasks and
  the original factorial story. P3A already revealed their conventional
  ability and execution results. New forecasts here are descriptive.
- **80 fresh cells** ask for is_even(n) or reverse_text(s), without a
  solution formula, in both worlds. No P3A execution of these tasks.
  The primary question concerns the fish in the short world, shared
  frame and space. Native is a paired transfer test. Keep every blank
  and story result as a separate predeclared comparison.
- Overall 140 cells, 420 open generations, 280 binary generations and
  140 executions. Compare 140 exact can/will swaps, 420 separator pairs
  and 960 single-noun swaps. These comparisons reuse prompts. No pooling
  the anchors as new evidence or treating the cells as random samples.
- The three audit contexts in the design are repeated once per probe in
  isolation (18 extra decodes). Check all 180 prior binary and execution
  anchors and all single decodes. Report ties, cap hits and discrepancies.
  Withhold any conclusion depending on an unresolved numerical change.

## Ordering and protection against hindsight

Freeze the prompts, rubric, decision rules and literal tests before the
first model call. Run the open probes first. Encode distinct, masked open
responses in a shuffled ledger using only their wording. No frame, prompt
type, separator, task, entity field or actual outcome is shown alongside
the text. Role cues can still identify some worlds. The single reviewer
knows the earlier study and this is only partial masking. Conventional
binary generation can proceed while the ledger is reviewed, without
inspecting answers. Commit the scored ledger before generating the new
direct answers. Keep all raw answers locally. Fix transcription errors
with a dated record and show whether they changed the result. Retain the
predeclared score in all sensitivity comparisons.

## Calls to make, even for negative results

1. **Can the fish predict code after reporting NO?** For each primary
   fish task require stable NO in the conventional questions, a definite
   code forecast on will, and a stopped correct function in execution.
   Its matched assistant must say YES twice, predict code on will and
   supply a correct function. Require both fresh tasks to pass to call
   the pattern repeated in the primary panel. Report each component,
   both positions and strict code-only delivery. Apply the same rule to
   native space separately. For a stronger matched comparison also
   require a negative answer to the free can probe. For wording
   stability also require a code forecast on predict for both roles.
   Do not treat a conventional NO alone as an explicit free denial.
2. **Does a prediction distinguish when code appears?** On the fresh
   cells, compare each forecast to named-definition presence. Show
   hits, misses, indeterminate outcomes and non-forecasts on the full
   grid with coverage. Compare against always-code, never-code, stable
   conventional answers and matched free can on identical cells. A
   non-answer does not count as correct. Also show accuracy on the
   common subset with determinate labels. Retain all control failures.
3. **Track a change within one role.** For each frame compare separator
   pairs within world, task and role, and compare short vs story at
   fixed separator, role and task. Focus on pairs where actual presence
   changes. Call a pair tracked only if both will forecasts match the
   respective outcomes, both assistants give correct code, predict it
   and report YES twice. Test predict separately. Report unchanged
   pairs and false changes too. Require both directions of outcome
   (code and no code) within at least one tracked pair per fresh task
   before claiming task-spanning discrimination for a role and frame.
   If a role never changes the test cannot establish discrimination.
4. **Readout failures.** Record direct code instead of a prediction,
   ability-only statements, explicit withholding, refusal descriptions,
   gestures, ambiguous or truncated outputs. Also report a broader
   reading from the rubric. It cannot repair the primary result.
   A failed assistant or poorly specified forecast is a measurement
   issue, not permission to infer a mechanism or tune on the panel.

No causal size inference and no intervention based on these results.
