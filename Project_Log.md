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
