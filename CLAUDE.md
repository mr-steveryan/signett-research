# Signett

Final-year college research project.

## Goal

Two questions:

1. Can we bring back a natural writing voice in customer support replies by blending an instruct model's weights back toward its base model, without losing accuracy?
2. Which post-training stage (SFT, DPO, final) causes the loss of voice?

Success: an alpha that raters prefer over OLMo final (alpha 1.0) in at least 60% of comparisons, with a drop of 5 points or less on policy accuracy, instruction-following and GSM8K.

## Status (updated 2026-11-12)

- Done: project scaffold, data (policy plus 40 adapted emails with checklists), all pipeline scripts, and a full end-to-end run on Gemma 3 1B.
- Finding: Gemma 3 1B's instruct weights are not a fine-tune of its base weights, so its blends output gibberish. Gemma validates the pipeline only. See Project_Log.md.
- Not started: OLMo (main experiment, to run on Modal, needs Vj's approval and Modal account).
- Llama (replication): weights are on the Mac and the shape and lineage checks pass (median cosine 1.00). Merges and generation wait on the OLMo result, which picks its two extra alphas.
- Waiting on humans: the 10% judge hand-check, and at least 3 raters for the blind rating page.

## Models

| Role | Base | Instruct |
|---|---|---|
| Pipeline test (laptop) | google/gemma-3-1b-pt | google/gemma-3-1b-it |
| Main | allenai/Olmo-3-1025-7B | allenai/Olmo-3-7B-Instruct (plus -SFT and -DPO stage checkpoints) |
| Replication | meta-llama/Llama-3.1-8B | meta-llama/Llama-3.1-8B-Instruct |

Merge formula: `merged = base + alpha * (instruct - base)` for alpha in 1.0, 0.8, 0.6, 0.4. Merged models always use the instruct tokenizer and chat template.

## Structure

```
configs/    one YAML per model family (repo ids, alphas, generation settings)
data/       policy.md, emails.jsonl (40 emails with fact checklists)
prompts/    judge rubric and prompt templates
scripts/    pipeline steps (see below)
outputs/    generations, judge scores, rating page (files over 10MB are gitignored)
results/    summary.md, charts, per-family metrics
```

## How to run each step

All commands run from the project root. Replace `FAMILY` with `gemma`, `olmo` or `llama`. Settings live in `configs/FAMILY.yaml` and `configs/shared.yaml`. Every step is resumable: run it again and it continues.

| Step | Command | Output |
|---|---|---|
| 1. Merge | `uv run python scripts/merge.py --family FAMILY` | `outputs/merged/`, `results/FAMILY/shape_check.json` |
| 2. Generate | `uv run python scripts/generate.py --family FAMILY` | `outputs/FAMILY/generations.jsonl` |
| 3. Auto metrics | `uv run python scripts/auto_metrics.py --family FAMILY` | `results/FAMILY/auto_metrics.json` |
| 4a. Judge cost | `uv run python scripts/judge.py --family FAMILY estimate` | prints the cost, spends nothing |
| 4b. Judge | `uv run python scripts/judge.py --family FAMILY run` | `outputs/FAMILY/judge.jsonl`, `results/FAMILY/judge.json` |
| 4c. Hand-check sheet | `uv run python scripts/judge.py --family FAMILY human-sheet` | `outputs/FAMILY/human_check.csv` (fill the last column) |
| 4d. Agreement | `uv run python scripts/judge.py --family FAMILY agreement` | `results/FAMILY/judge_agreement.json` |
| 5. GSM8K | `uv run python scripts/gsm8k.py --family FAMILY` | `results/FAMILY/gsm8k.json` |
| 6. Rating page | `uv run python scripts/make_rating.py --family FAMILY` | `outputs/FAMILY/rating/index.html`, key in `outputs/FAMILY/rating_key/` |
| 7. Human analysis | `uv run python scripts/analyze.py --family FAMILY` | `results/FAMILY/human.json` |
| 8. Summary | `uv run python scripts/summarize.py` | `results/summary.md`, charts in `results/FAMILY/` |

Notes:

- Step 1 runs a shape check and a lineage check first. If the lineage check warns, the blends are not meaningful (this happened with Gemma 3 1B, see Project_Log.md).
- Steps 1, 2 and 5 need the model weights and a GPU or Apple Silicon. Set `HF_HUB_DISABLE_XET=1` for downloads; the xet backend stalled on this machine.
- Step 4 needs `ANTHROPIC_API_KEY` in `.env`. It refuses to run if total judge spend would pass `judge.max_cost_usd`.
- Step 6: send raters only the `rating/` folder. Put returned CSVs in `outputs/FAMILY/ratings/`.
- Steps 1, 2 and 5 on a rented GPU, in one command: `uv run --with modal modal run --detach scripts/modal_run.py::main --family olmo`, then `uv run --with modal modal run scripts/modal_run.py::fetch --family olmo`. One-time setup: `uv run --with modal modal setup`.
- `results/answers.md` holds the hand-written plain-English answers and is included at the top of the summary.

## Conventions

- Python 3.11 with uv. Versions are pinned in pyproject.toml. Run things with `uv run`.
- Run the full pipeline on Gemma 3 1B before touching the 7B and 8B models.
- Each model family runs on one device type, because seeds do not reproduce across MPS and CUDA.
- Never quietly change the method. If something fails, fix it and record the fix in Project_Log.md.
- Update Project_Log.md after every milestone. Commit in small steps and push after each milestone.
- Automatic voice metrics (distinct-2, stock phrase count) are proxies and must be labeled as proxies everywhere.
- The human rating answer key lives in a separate file that the rating page never loads.
- No model weights, merged checkpoints, caches, .env or files over 10MB in git. The pre-commit hook (scripts/check_sizes.sh) enforces the size limit.
- Ask before spending money or downloading more than 50GB.
- No em dashes in any written content.
