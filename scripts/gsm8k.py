"""General reasoning check: 100 GSM8K problems per model via lm-evaluation-harness.

The same 100 test problems (fixed by gsm8k.subset_seed) are used for every model.
Greedy decoding, 5 few-shot examples. Chat models get the chat template with the
few-shot examples as earlier turns. The base model gets the plain few-shot prompt.

Two scores are saved:
  - strict: the answer must follow the "#### 42" format shown in the few-shot examples.
  - flexible: the last number in the output is taken as the answer.
The headline score is "flexible", because instruct models often answer in prose.
With n=100 the 95% margin of error is roughly 9 points, so intervals are saved too.

Usage:
  uv run python scripts/gsm8k.py --family gemma
  uv run python scripts/gsm8k.py --family gemma --models a1.0 --n 10   # smoke test
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config, pick_device, results_dir, runs_for  # noqa: E402

GSM8K_TEST_SIZE = 1319


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--n", type=int, help="override the number of problems (smoke test only)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    from lm_eval import simple_evaluate

    cfg = load_config(args.family)
    gcfg = cfg["gsm8k"]
    n = args.n or gcfg["n_problems"]
    indices = sorted(random.Random(gcfg["subset_seed"]).sample(range(GSM8K_TEST_SIZE), gcfg["n_problems"]))[:n]
    device = pick_device()
    path = results_dir(args.family) / ("gsm8k.json" if not args.n else f"gsm8k_smoke_n{n}.json")
    results = json.loads(path.read_text()) if path.exists() else {}

    for run in runs_for(cfg):
        if args.models and run.key not in args.models:
            continue
        if run.model in results and not args.force:
            print(f"{run.model}: already done")
            continue
        print(f"{run.model}: GSM8K on {n} problems ({device})")
        seed = gcfg["subset_seed"]
        res = simple_evaluate(
            model="hf",
            model_args={"pretrained": run.source, "dtype": "bfloat16" if device != "cpu" else "float32"},
            tasks=["gsm8k"],
            num_fewshot=gcfg["num_fewshot"],
            samples={"gsm8k": indices},
            batch_size=args.batch_size,
            device=device,
            apply_chat_template=run.chat,
            fewshot_as_multiturn=run.chat,
            random_seed=seed, numpy_random_seed=seed, torch_random_seed=seed, fewshot_random_seed=seed,
            log_samples=False,
            bootstrap_iters=0,
        )
        m = res["results"]["gsm8k"]
        strict = m.get("exact_match,strict-match")
        flexible = m.get("exact_match,flexible-extract")
        lo, hi = wilson(flexible, n)
        results[run.model] = {
            "n": n, "strict": strict, "flexible": flexible,
            "flexible_ci95": [lo, hi], "chat_template": run.chat, "subset_seed": seed,
        }
        path.write_text(json.dumps(results, indent=2))
        print(f"  strict={strict:.3f} flexible={flexible:.3f} (95% CI {lo:.2f} to {hi:.2f})")
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
