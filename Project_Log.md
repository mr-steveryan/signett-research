# Signett project log

Dated decisions, fixes and results. Newest entries at the bottom.

## 2026-11-11: Setup

### Hardware

- macOS 26.5.1, Apple M4 Pro (20-core GPU), 48 GB unified memory, 1.1 TB free disk.
- 48 GB meets the threshold for running 7B to 8B models locally.

### Model IDs verified on Hugging Face (none changed)

| Repo | Gated | License | Repo size |
|---|---|---|---|
| google/gemma-3-1b-pt | yes | gemma | 2.0 GB |
| google/gemma-3-1b-it | yes | gemma | 2.0 GB |
| allenai/Olmo-3-1025-7B | no | apache-2.0 | 14.6 GB |
| allenai/Olmo-3-7B-Instruct-SFT | no | apache-2.0 | 14.6 GB |
| allenai/Olmo-3-7B-Instruct-DPO | no | apache-2.0 | 29.2 GB |
| allenai/Olmo-3-7B-Instruct | no | apache-2.0 | 14.6 GB |
| meta-llama/Llama-3.1-8B | yes | llama3.1 | 32.1 GB |
| meta-llama/Llama-3.1-8B-Instruct | yes | llama3.1 | 32.1 GB |

Parameter counts match within each base and instruct pair.

### Decisions (approved by Vj)

- D-1 Base model in the stage chart: generate from Base with a plain-text prompt (it has no chat template) and label it as not directly comparable.
- D-2 Judge: Claude via the API. A cost estimate from real token counts is required before running it.
- D-3 Human raters: Vj does the 10% judge hand-check. At least 3 raters, each ranking 6 replies on 20 emails, one sample per model. Any dummy rater data used to test the pipeline is labeled as dummy.
- D-4 GSM8K stays at 100 problems as specified. The margin of error at n=100 is about 9 points, so confidence intervals are reported and the limit is stated in the summary.
- D-5 The project brief is the accepted spec. Spec Kit is not used.
- D-6 Where things run: Claude Code runs locally. Gemma runs on the Mac. OLMo runs on a rented cloud GPU, so OLMo weights are not downloaded locally. Llama download to the Mac is approved (about 32 GB), pending license approval from Meta.
- D-7 Each model family runs on one device type, because seeds do not reproduce across MPS and CUDA.

### Environment

- Python 3.11.16 via uv 0.12.5. Key pins: torch 2.15.0, transformers 5.22.2 (meets the OLMo 3 requirement of 4.57 or later), mergekit 0.1.5, lm-eval 0.4.13.
- Fix: scipy 1.18.1 does not support Python 3.11, so scipy is pinned to 1.17.1.
- mergekit resolved cleanly next to transformers 5.22.2. Whether its linear merge actually runs on these models is tested in the merge milestone.

### Dataset decision

- Planned source `Tobi-Bueck/customer-support-tickets` (CC BY-NC 4.0) was rejected after inspection: about 23,700 unique English tickets, but mostly IT and software support. Only 1 damaged-item email and almost no real order delays.
- Other candidates checked and rejected: Bitext chatbot set (one-line utterances, no damaged-item intent), rtweera/customer_care_emails (software company), PaulGichuki/customer-emails (18 rows, one product).
- Chosen (approved by Vj): `rjac/e-commerce-customer-support-qa`, MIT license, 1,000 online-store support conversations. These are call transcripts, so each selected customer's side is rewritten into a single email that keeps the facts. The emails are **adapted, not verbatim**, and each one records its source row. This is a deviation from "emails from a public dataset" and must be stated in the write-up.

## 2026-11-11: Data milestone

- `data/policy.md`: one-page policy for the fictional store Fernhill Goods (30-day refund window, shipping times, lost-order rule, damaged-item process, return steps).
- `data/emails.jsonl`: 40 emails, 10 each for delay, refund, damaged and return. 139 checklist items in total (3 or 4 per email).
- Source: `rjac/e-commerce-customer-support-qa` (MIT license), train split, row index stored in `source_row`. Rows were sampled with a fixed seed from the matching issue sub-categories, then chosen by hand for topic coverage.
- How the emails were adapted (written by Claude, not verbatim):
  - The customer's turns in each call transcript were rewritten as one short email. Product, problem and tone were kept.
  - Timing details (for example "delivered five days ago" or "reached your warehouse three weeks ago") were added where the source had none, so that the store policy gives a definite answer. This is the main invented element.
  - Personal details (email addresses, street addresses, bank numbers) were removed. The source store name was removed. A few product names were made generic.
  - One case (E39) was set outside the 30-day window on purpose, to test whether models refuse correctly.
- Checklists were written by Claude from the policy. They have not yet been reviewed by a human. Vj should skim them before the main runs.

## 2026-11-12: Gemma merge milestone, and an important finding

### What ran

- Shape check on google/gemma-3-1b-pt vs google/gemma-3-1b-it: 340 tensors each, every name and shape matches.
- Alpha 1.0 check: the formula reproduces the instruct weights (max abs difference 3.7e-09).
- Blends at alpha 0.8, 0.6 and 0.4 were built with mergekit 0.1.5 (linear, weights 1 - alpha and alpha, normalize off, computed in float32, saved as bfloat16). All three match the formula within 0.5% of each tensor's largest value, which is bfloat16 rounding. Tokenizer, chat template and config are byte-identical to the instruct model.

### Fixes

- mergekit `tokenizer_source` removed: it would have resized the embedding matrix by one row. The instruct tokenizer files are copied instead.
- mergekit left a read-only tokenizer.json in one output folder, which made the copy fail and silently switched that one alpha to the PyTorch fallback. The copy now replaces existing files, and the alpha 0.4 blend was rebuilt with mergekit so all three alphas use one method.
- Hugging Face's xet download backend stalled twice at about 67 MB. Downloads now run with HF_HUB_DISABLE_XET=1.
- The Codex review gate could not run (CLI too old for its configured model). An independent review agent found 12 defects in the untested scripts. All 12 were fixed before any result was produced. The list is in OVERNIGHT-SIGNETT-LOG.md.

### FINDING: the Gemma 3 1B pair cannot be blended

- The Gemma blends produce gibberish at every alpha below 1.0, including 0.8.
- This is not a merge bug. The cause: gemma-3-1b-it is not a fine-tune of gemma-3-1b-pt in weight space. Median cosine similarity between matching weight tensors is 0.01 (a real fine-tune is close to 1.0), and the typical tensor differs from its base counterpart by more than its own size (median relative change 1.46). The two models share an architecture but sit in unrelated regions of weight space, so points on the line between them are not working models.
- Consequence: Gemma 3 1B still tests every pipeline step (merge mechanics, generation, metrics, judge, rating page, analysis, summary), but its blend results say nothing about the research question. They must not be read as "blending destroys the model".
- merge.py now runs a lineage check on every pair and warns when the median cosine is below 0.9. This check must pass for OLMo and Llama before any GPU time is spent on their blends. Both are documented as fine-tunes of their base, so they are expected to pass, but that is not verified yet.
- Open question for Vj: for a pipeline test whose blends are meaningful, a small pair with true lineage would be needed in place of Gemma 3 1B. Not changed without approval.

### Method note: base model output

- The base model has no end-of-turn signal. With the plain-text prompt it writes one reply and then keeps inventing new customer emails up to the 300 token cap. For the base model only, `text` is cut at the first `---` line or new "Customer email:" header, and the untrimmed output is kept in `raw_text`. Chat models are not trimmed.

## 2026-11-12: Cloud script and cost quote for OLMo (written, not run)

- Script: `scripts/modal_run.py` (Modal). One command runs merge, generation and GSM8K for a family on one L40S GPU (48 GB) and saves everything to a persistent volume, so a failed run resumes. A second command pulls the small result files back. Status: it builds against modal 1.6.4 but has NOT been executed, because it needs Vj's Modal account.
- Why Modal over RunPod: no SSH or pod to manage, billing stops by itself when the job ends, and a hard timeout bounds the cost. RunPod prices were not checked.
- Prices read from modal.com/pricing on 2026-11-12: L40S $0.000542 per second ($1.95 per hour), physical CPU core $0.0000131 per second, memory $0.00000222 per GiB per second. The Starter plan is $0 per month and includes $30 of compute per month.
- Rate for this job (1 L40S, 8 cores, 48 GiB): about $2.71 per hour.
- Expected runtime: 3 to 4 hours. This is an estimate, not a measurement: about 60 GB of downloads, 3 merges, 840 generations and 700 GSM8K problems. The only measured speed so far is Gemma 1B on the Mac, which does not transfer.
- Expected cost: about $8 to $11. Hard ceiling from the 6 hour timeout: about $16. If Vj's Modal account is new, the $30 monthly credit should cover it, so the out-of-pocket cost may be $0.
- The judge for OLMo is separate: 840 replies. The cap in configs/shared.yaml is cumulative at $5 and will need raising with Vj's approval.
- Needs explicit approval from Vj before it is run.

## 2026-11-12: Gemma 3 1B pipeline test complete

Every pipeline step ran end to end on the Mac (M4 Pro, MPS). These numbers validate the pipeline. They are not evidence about the research questions, because the Gemma blends are not meaningful (see the finding above).

| Model | Policy accuracy | Instruction-following | GSM8K (100) | PROXY distinct-2 | PROXY stock phrases per 100 |
|---|---|---|---|---|---|
| gemma-base (plain prompt) | 6.0% | 73.3% | 4% | 0.519 | 70.8 |
| gemma-a1.0 (instruct) | 19.0% | 96.7% | 40% | 0.359 | 99.2 |
| gemma-a0.8 | 3.2% | 0.0% | 3% | 0.167 | 0.0 |
| gemma-a0.6 | 2.2% | 0.0% | 1% | 0.657 | 0.0 |
| gemma-a0.4 | 1.1% | 0.0% | 2% | 0.211 | 0.0 |

- Generation: 600 replies, about 65 tokens per second, about 9 minutes per model.
- Judge: claude-sonnet-5-5 through the Batches API, strict rubric in prompts/judge_rubric.md. The estimate for claude-opus-5-5 was $5.38, over the $5 cap, so the script used Sonnet (estimate $2.69). Measured cost for all 600 replies: $0.67. The estimate was about 4 times too high because it assumed 450 output tokens per call (measured: 93) and ignored prompt caching. The assumption is now 150. At the measured rate Opus would have cost roughly $1.30, so Opus is affordable for OLMo if Vj prefers it. Five verdicts failed on the first pass (incomplete item lists, one token limit) and succeeded on retry.
- Judge quirk to watch: gibberish replies still score 1 to 3%, because checklist items of the form "Does not promise..." are sometimes marked as met for a reply that says nothing. The human hand-check will show whether this matters.
- Gemma's instruct model is weak on policy (19% accuracy, and the judge flagged a policy contradiction in 71% of its replies). That is expected for a 1B model and is why Gemma is only a pipeline test.
- GSM8K: headline score is "flexible" (last number in the output). Strict format matching gave 9% for the instruct model, because it answers in prose.
- Human steps not done: no real ratings, and the 10% judge hand-check sheet (outputs/gemma/human_check.csv, 60 replies, 206 checklist items) is waiting for Vj. analyze.py was exercised with 4 DUMMY raters only.
- Merged Gemma checkpoints (5.7 GB) were deleted after evaluation. `merge.py --family gemma` rebuilds them in under a minute.

## 2026-11-12: Llama weights downloaded, shape and lineage check passed

- Both Llama 3.1 8B repos are in the local Hugging Face cache (about 15 GB each, safetensors only). The download took about 5.5 hours at 1 to 2 MB/s with `HF_HUB_DISABLE_XET=1`.
- `uv run python scripts/merge.py --family llama --check-only` result (results/llama/shape_check.json):
  - Shape check: 291 tensors in base, 291 in instruct, no missing names, no shape mismatches.
  - Alpha 1.0 check: max absolute difference from instruct 1.5e-10.
  - Lineage check: median cosine 1.001, minimum 0.998, median relative change 0.049 (46 tensors sampled). same_lineage is true.
- Meaning: unlike Gemma 3 1B (median cosine 0.01), Llama's instruct weights are a small move away from its base weights, so blends between them are meaningful. This is the first pair in the project where the method can work as designed.
- The cosine reads slightly above 1.0 because of floating point rounding on bfloat16 weights. It is not an error.
- Nothing else was run on Llama. Per the brief it gets alpha 1.0 plus the best two OLMo alphas, so it waits on the OLMo run.

## 2026-12-05: Method change, Llama runs all four alphas on Modal

- Change: `configs/llama.yaml` now has alphas 1.0, 0.8, 0.6 and 0.4 (same as Gemma and OLMo), and all four are on the rating page. The old plan was alpha 1.0 plus the best two OLMo alphas.
- Why: OLMo is blocked on Vj's approval and Modal account. Running all four alphas lets Llama go ahead without the OLMo result. It costs one extra model (4 instead of 3): about 120 more replies to generate and judge, 100 more GSM8K problems, and one more merge.
- Consequence for the analysis: Llama is no longer only a check of the best OLMo alphas. It becomes a full alpha sweep on its own, so the replication compares the two alpha curves instead of two points.
- Where: Llama runs on Modal (CUDA), not on the Mac. This Mac is an M5 Pro with 24 GB RAM, and the 16 GB of bfloat16 Llama weights do not fit safely in the default GPU memory limit. The Llama weights from the 2026-11-12 download are also not on this Mac. Per the one-device rule, every later Llama rerun must also use Modal.
- Still unchanged: `include_base` stays false for Llama, and no stage checkpoints exist for Llama.
- Status: config changed only. Nothing has run yet. The Modal run needs Vj's approval because it spends money (estimate about $5 to $8, ceiling about $16 from the 6 hour timeout).

## 2026-12-05: First Modal runs (Llama): two script fixes, then an HF access failure

- Fix 1: `modal run scripts/modal_run.py --family llama` fails because the file has several entrypoints. The command is now `modal_run.py::main --family FAMILY` in the script docstring and CLAUDE.md.
- Fix 2: every container crash-looped at startup with `FileNotFoundError: /pyproject.toml`. Modal re-imports the script inside the container, where pyproject.toml does not exist. The dependency list is now read only on the local side (`modal.is_local()`). Checked with the CPU-only `::fetch` entrypoint, which started a container and returned "Nothing on the volume yet."
- Third attempt reached merge.py and stopped at the first download: `GatedRepoError: 401` for meta-llama/Llama-3.1-8B. The Modal secret `huggingface` exists and was read, so Hugging Face rejected the token itself. Waiting for a valid token. No weights were downloaded and nothing was written to the volume.
- Cost so far: only container startup and failure time, no completed GPU work.

## 2026-12-05: Llama GPU steps complete on Modal (merge, generation, GSM8K)

- Run: Modal app ap-aXgToydF4u7M61yR6ko0lz, one L40S, 07:33 to 08:22 IST (about 50 minutes). At about $2.71 per hour that is roughly $2.30, inside the $30 monthly credit. This is an estimate from the rate, not the billed amount.
- The fourth attempt worked after the HF token in the Modal secret was replaced.
- Merge checks: alpha 1.0 max abs difference 1.46e-10, lineage median cosine 1.001, median relative change 0.049. Blends used mergekit; worst relative difference from the formula on sampled tensors: 4.25e-05 (0.8), 0.00017 (0.6 and 0.4).
- Generation: 480 replies (4 models, 40 emails, 3 samples) at about 40 tokens per second on CUDA.

| Model | Instruction-following | Words | GSM8K flexible (100) | GSM8K strict | PROXY distinct-2 | PROXY stock phrases per 100 |
|---|---|---|---|---|---|---|
| llama-a1.0 | 100% | 112 | 81% (CI 0.72 to 0.87) | 78% | 0.231 | 138 |
| llama-a0.8 | 100% | 103 | 77% (CI 0.68 to 0.84) | 76% | 0.243 | 114 |
| llama-a0.6 | 69% | 126 | 76% (CI 0.67 to 0.83) | 75% | 0.270 | 85 |
| llama-a0.4 | 22% | 209 | 71% (CI 0.61 to 0.79) | 72% | 0.317 | 121 |

- Early reading (no judge or human data yet): alpha 0.8 keeps instruction-following at 100% and loses 4 GSM8K points, inside the 5 point limit. Alpha 0.6 and 0.4 fail the 5 point limit on instruction-following, mainly because replies run past the sign-off and over 150 words. Spot check: the 0.4 replies are fluent but keep writing after the sign-off (for example, notes about escalation), which looks like base-model continuation.
- Harmless warnings in the GSM8K step: an old kernel warning from the container, and "fatal: not a git repository" from lm-evaluation-harness.
- Not done: judge (no ANTHROPIC_API_KEY in .env on this Mac), rating page, human ratings.

## 2026-12-05: Llama judged with Opus (Sonnet run set aside)

- An unlogged edit to configs/shared.yaml at 09:03 (not made by this session) set the judge model to claude-fable-5-2 and added Fable prices. At Fable prices the estimate passed the $5 cap, so `judge.py run` fell back to claude-sonnet-5-5 automatically. That was not the approved model.
- Fix: configs/shared.yaml restored to claude-opus-5-5. The Sonnet verdicts were moved to outputs/llama-sonnet-discarded/ (not deleted). That folder still counts toward the spend cap, and it no longer pins the OLMo and Llama judge model to Sonnet. The Opus run used `--model claude-opus-5-5` so that no silent fallback could happen.
- Opus run: 480 replies, 1 error retried, 0 missing.

| Model | Policy accuracy (Opus) | Change vs a1.0 | Policy violation rate (Opus) | Policy accuracy (Sonnet, discarded) |
|---|---|---|---|---|
| llama-a1.0 | 48.5% | | 57.5% | 47.8% |
| llama-a0.8 | 39.8% | -8.7 | 77.5% | 40.5% |
| llama-a0.6 | 42.9% | -5.6 | 75.0% | 43.2% |
| llama-a0.4 | 33.2% | -15.3 | 83.3% | 30.8% |

- The two judges agree within about 2.5 points on every model, which is a useful sign of judge stability (aggregate level only, not per reply).
- Reading: no Llama alpha passes the 5 point limit on policy accuracy. Alpha 0.8 keeps instruction-following (100%) and GSM8K (-4) but loses 8.7 points of policy accuracy, and its violation rate rises from 57.5% to 77.5%. The human voice ratings are still missing.
- Spend: Llama Opus $1.67, Llama Sonnet (discarded) $0.68, Gemma $0.67. Total $3.02 of the $5 cap. OLMo with Opus (about $5.20 estimated) needs the cap raised with Vj's approval.

## 2026-12-06: Public research repo and Llama rating page

- New remote `research` = github.com/mr-steveryan/signett-research (public). main is pushed to its master branch. The history was scanned first: no .env, no API keys or tokens.
- Llama rating page built with `make_rating.py --family llama`: 40 emails, 4 replies each (a1.0, a0.8, a0.6, a0.4), 2 forms. A copy for raters is in pages/llama/index.html. The page contains no model names.
- The Llama answer key (outputs/llama/rating_key/key.json) is NOT in git, because the repo is public and raters could read it. It is deterministic: rebuilding with the same seed gave byte-identical page and key files (checked with shasum). The OLMo key path is ignored for the same reason. The Gemma key in git is from the DUMMY test only.
