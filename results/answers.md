## Answers so far (updated 2026-11-12)

**Neither research question is answered yet.** Only the laptop pipeline test on Gemma 3 1B has run. The main OLMo 3 experiment and the Llama replication have not run, and no human has rated anything.

1. Can blending restore voice without losing accuracy? Not known yet. The Gemma test cannot speak to it, because Gemma 3 1B's instruct weights turned out not to be a fine-tune of its base weights (median cosine similarity 0.01), so every Gemma blend below alpha 1.0 produces gibberish. That is a property of this one model pair, not evidence about blending.
2. Which training stage causes the loss of voice? Not known yet. Only OLMo publishes separate SFT and DPO checkpoints, and OLMo has not run.
3. What the Gemma test does show is that every step of the pipeline works end to end: shape and lineage checks, merging, generation, the LLM judge, instruction-following checks, GSM8K, the blind rating page and the analysis.
4. One proxy observation, to be treated with care: Gemma's base model used more varied wording (distinct-2 of 0.52 versus 0.36) and fewer stock phrases (71 versus 99 per 100 replies) than its instruct model. This matches the project's premise but is a proxy on a 1B model, not a human judgment.
