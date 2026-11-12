# Signett

Final-year college research project.

## Goal

Two questions:

1. Can we bring back a natural writing voice in customer support replies by blending an instruct model's weights back toward its base model, without losing accuracy?
2. Which post-training stage (SFT, DPO, final) causes the loss of voice?

Success: an alpha that raters prefer over OLMo final (alpha 1.0) in at least 60% of comparisons, with a drop of 5 points or less on policy accuracy, instruction-following and GSM8K.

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

All commands run from the project root. `FAMILY` is `gemma`, `olmo` or `llama`.

Steps are added here as each script lands. See Project_Log.md for status.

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
