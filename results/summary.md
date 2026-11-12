# Signett results summary

## Answers so far (updated 2026-11-12)

**Neither research question is answered yet.** Only the laptop pipeline test on Gemma 3 1B has run. The main OLMo 3 experiment and the Llama replication have not run, and no human has rated anything.

1. Can blending restore voice without losing accuracy? Not known yet. The Gemma test cannot speak to it, because Gemma 3 1B's instruct weights turned out not to be a fine-tune of its base weights (median cosine similarity 0.01), so every Gemma blend below alpha 1.0 produces gibberish. That is a property of this one model pair, not evidence about blending.
2. Which training stage causes the loss of voice? Not known yet. Only OLMo publishes separate SFT and DPO checkpoints, and OLMo has not run.
3. What the Gemma test does show is that every step of the pipeline works end to end: shape and lineage checks, merging, generation, the LLM judge, instruction-following checks, GSM8K, the blind rating page and the analysis.
4. One proxy observation, to be treated with care: Gemma's base model used more varied wording (distinct-2 of 0.52 versus 0.36) and fewer stock phrases (71 versus 99 per 100 replies) than its instruct model. This matches the project's premise but is a proxy on a 1B model, not a human judgment.

## Gemma 3 1B (pipeline test only)

| Model | Stage | Alpha | Human mean rank | Win rate vs final | Policy accuracy | Instruction-following | GSM8K (95% CI) | PROXY distinct-2 | PROXY stock phrases per 100 |
|---|---|---|---|---|---|---|---|---|---|
| `gemma-base` | base | 0.0 | - | - | 6.0% | 73.3% | 4% (2 to 10) | 0.519 | 70.8 |
| `gemma-a1.0` | final | 1.0 | - | - | 19.0% | 96.7% | 40% (31 to 50) | 0.359 | 99.2 |
| `gemma-a0.8` | blend | 0.8 | - | - | 3.2% | 0.0% | 3% (1 to 8) | 0.167 | 0.0 |
| `gemma-a0.6` | blend | 0.6 | - | - | 2.2% | 0.0% | 1% (0 to 5) | 0.657 | 0.0 |
| `gemma-a0.4` | blend | 0.4 | - | - | 1.1% | 0.0% | 2% (1 to 7) | 0.211 | 0.0 |

Notes:

- **WARNING: the blends for this family are not meaningful.** The instruct weights are not a fine-tune of the base weights (median cosine similarity 0.01; a real fine-tune is close to 1.0), so blended models output broken text. Read the blend rows as a pipeline test only.
- Human ratings: not collected yet. The human columns are blank.
- Judge check: the 10% human hand-check has not been done yet, so policy accuracy is unverified.
- A dash means not measured. Base is prompted with plain text (no chat template) and is not directly comparable.
- distinct-2 and stock phrase counts are automatic PROXIES for voice, not measurements of it.
- GSM8K uses 100 problems, so its margin of error is about 9 points. A 5 point difference is within noise.

Success bar (preferred over final in at least 60% of comparisons, with a drop of 5 points or less on accuracy, instruction-following and GSM8K):

- `gemma-a0.8`: human preference not measured; accuracy drop +15.8 pts; instr drop +96.7 pts; gsm8k drop +37.0 pts. Verdict: does not meet the success bar.
- `gemma-a0.6`: human preference not measured; accuracy drop +16.9 pts; instr drop +96.7 pts; gsm8k drop +39.0 pts. Verdict: does not meet the success bar.
- `gemma-a0.4`: human preference not measured; accuracy drop +17.9 pts; instr drop +96.7 pts; gsm8k drop +38.0 pts. Verdict: does not meet the success bar.

![voice_vs_accuracy.png](gemma/voice_vs_accuracy.png)

![voice_by_stage.png](gemma/voice_by_stage.png)
