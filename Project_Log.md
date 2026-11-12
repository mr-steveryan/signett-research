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
