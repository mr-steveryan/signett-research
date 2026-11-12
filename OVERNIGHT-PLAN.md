# Overnight plan of record: Signett, night of 2026-11-11

Source of truth for scope is the project brief summarized in CLAUDE.md and the decisions in Project_Log.md. This file only orders tonight's work.

## Scope (approved by Vj before bed)

- Core: finish every script and run Gemma 3 1B end to end.
- Stretch: cloud GPU script plus cost quote for OLMo (written, NOT run). Llama download only if Meta has granted access AND the measured connection speed makes 32 GB finishable.
- Not tonight: any OLMo run, any rented GPU, any spending except the judge under the rule below.

## Spending and approval rules

- No rented GPU. No purchases.
- Judge (Claude API): run it only if `ant auth status` shows an active profile, or ANTHROPIC_API_KEY is set. Verify with one tiny call first. Stop if the token-count estimate for the Gemma judge run exceeds $5. Otherwise the judge ships as a dry run and policy accuracy stays blank.
- Downloads: Gemma (4 GB) and Llama (32 GB) are approved. OLMo is not to be downloaded locally.
- Human steps (10% judge hand-check, blind ratings) cannot be done overnight. Any dummy rater data must be labeled DUMMY in file names and in every table that uses it.

## Waves

| Wave | Scope | Done looks like |
|---|---|---|
| W0 | Pre-flight: plan, log, safety net | This file and the log committed |
| W1 | Merge and generation on Gemma | Shape check passes, 3 blends verified against the formula, a 2-email smoke generation works for every Gemma run |
| W2 | Automatic evaluation scripts | auto_metrics.py (instruction-following plus proxies), judge.py (dry run or live per the rule), gsm8k.py all run on Gemma |
| W3 | Human rating tooling | Rating page, separate answer key, analyze.py with a significance test, exercised with DUMMY rater CSVs |
| W4 | Full Gemma run and results | 40 emails x 3 samples for all 5 Gemma runs, GSM8K 100 per model, results/summary.md, two charts |
| W5 (stretch) | Cloud script for OLMo | One-command script, resumable, cost quote with sources. Not executed |
| W6 (stretch) | Llama download | Only under the rule above |

## Gates (every wave)

1. `uv run python -m compileall -q scripts` passes.
2. The wave's own smoke command runs clean on Gemma.
3. Codex read-only review of the wave diff. Real findings fixed in-wave, deferred ones logged with a reason.
4. Never commit a file over 10 MB (pre-commit hook enforces it).
5. Never quietly change the method. Any deviation goes in Project_Log.md.
