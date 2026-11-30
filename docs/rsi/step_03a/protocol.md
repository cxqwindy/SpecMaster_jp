# Step 03A baseline harness

Protocol `step_03a.v1`. This step locks the sft-v6.1 four-tool asset and wires a CPU harness to the frozen 02B-2 evaluator. It does not load the 32B weights, call an NMR predictor, score search-dev or gate-dev, sample a candidate, train, or start an API. It does not enter step 03B.

The frozen development data stays `rsi_runs/step_02b3_20261126T230922+0800`. Its logical SHA-256 stays `8b541261d30933cddad1a06ef78d3855df648b37cfca97f90c708c0622897be1`. The builder commit `d297e8be0eaa4254d76e8937bb4318936f95d7a8` remains the generator. Report wording is corrected in a new `audit_addendum.json`, not by editing that directory.

## A0

A0 is the sft-v6.1 training output at `saves/qwen3-32b-nmr-matching-tool/full-v6_1`, not checkpoint-63. The load path is that output directory when the weight, tokenizer, and config bytes match `checkpoint-61`. A trainer-state log difference is not a weight difference. Selection does not use a historical accuracy number. This step does not claim 85.4% and does not paste any historical accuracy onto the frozen development set.

The prepared profile id is `a0_v61_four_tool`. Its system text and flat tool list are the single pair recovered from `nmr_matching_tool_sft_v6_1.json`. The OpenAI wrapper around those tool objects is inferred. A rendered Hugging Face chat template is not proven byte-identical to the LLaMA-Factory qwen tool formatter.

The four tools are `count_atoms`, `spectral_match`, `check_substructure`, and `functional_group_scan`. That is an allowlist, not a claim that every sample calls all four or calls exactly four times. One allowlist constrains the system prompt, the schemas passed to `apply_chat_template`, and the tool instances that may be created. A request for `peak_assignment` is refused before create or execute. The production five-tool default is unchanged.

C0 means this four-tool agent with autonomous calls and the router off. It is not a tool-free LLM. Router-plus-agent and fixed tool order are later controls, not C0. This step only prepares the C0 path.

## Generation

The prepared entry uses the standalone code defaults: `max_turns=6`, `max_new_tokens=1024`, `do_sample=False`, `repetition_penalty=1.05`. `max_turns` counts assistant generations. A tool call uses one turn. The final answer uses one of those turns. The checkpoint `generation_config.json` samples with temperature 0.6 and is a different saved file. The code default is not claimed to be the historical evaluation setting. The budget is not raised.

## Data and scoring

The official entry reads `model_inputs.jsonl`, keeps `pair_id` and `record_id` outside the task, and sends only the physical task fields. A gold-bearing manifest row is not an inference input. `pair_id` 0 stays legal. Shards keep the global pair id and merge by `record_id`.

Predictions use the standalone profile. The answer field is the raw terminal assistant text. Reconstructed evidence is stored beside it and is not parsed. Duplicate JSON keys, a second answer, truncated JSON, and prose Yes/No stay invalid. An evidence-rebuild failure is not copied into `fail_reason`, so the rebuild cannot change the strict parse. Missing or identity-mismatched rows are integrity failures. A present invalid terminal stays in the coverage denominator. Unknown cost fields stay null.

`observed_task_sha256` is the SHA-256 of the user message actually handed to tool create or generation. It is left null when that boundary is not entered. It is not copied from the manifest.

## What this step runs

`scripts/rsi/step_03a_prepare_baseline.py` runs preflight, the audit addendum, asset hashing, and a synthetic CPU dry-run. The help text states which later command would use a GPU. `future-run` is not executed. gate-dev, test, and test_2000 are refused.

GPU assignment, smoke-sample size, and the time budget are pending in `03B_run_plan.json`. Eight 80GB A100 devices on this host are not an allocation.

## Plan relationship

`docs/rsi/step_03a/RSI_整体接入计划_v2.txt` is the plan copy. It replaces `RSI_整体接入计划_v1.txt`, which is not in this repository. The four-axis schedule in that plan is registered and is not executed here. `docs/rsi/step_03a/02B-3_独立验收.txt` records the accepted data freeze and the two report corrections that the addendum restates.
