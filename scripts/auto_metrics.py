"""Automatic metrics that need no model: instruction-following and voice proxies.

Instruction-following (per reply): under 150 words, has a greeting, has a sign-off.
The headline number is the share of replies that meet all three.

Voice PROXIES (clearly labeled as proxies, not measures of voice):
  - distinct-2: unique word bigrams / total word bigrams, pooled over a model's replies.
    Every model has the same number of replies, so the pooled values are comparable.
  - stock phrases: count of listed phrases (configs/shared.yaml) per 100 replies.

Usage:
  uv run python scripts/auto_metrics.py --family gemma
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config, out_dir, read_jsonl, results_dir  # noqa: E402

GREETING = re.compile(r"^\W*(hi|hello|hey|dear|greetings|good (morning|afternoon|evening|day))\b", re.I)
SIGNOFF = re.compile(
    r"\b(regards|sincerely|best|warmly|cheers|thank you|thanks|yours|take care|respectfully|"
    r"all the best|with appreciation|fernhill goods support|support team|customer support)\b",
    re.I,
)
WORD = re.compile(r"[A-Za-z0-9']+")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower().replace("’", "'"))


def has_greeting(text: str) -> bool:
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return bool(lines) and bool(GREETING.match(lines[0].strip()))


def has_signoff(text: str) -> bool:
    """A sign-off phrase in the last three non-empty lines, on a short line of its own."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return any(len(l.split()) <= 8 and SIGNOFF.search(l) for l in lines[-3:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    args = ap.parse_args()
    cfg = load_config(args.family)
    phrases = [p.lower() for p in cfg["stock_phrases"]]
    gens = read_jsonl(out_dir(args.family) / "generations.jsonl")

    per_model = defaultdict(list)
    for g in gens:
        t = g["text"]
        w = words(t)
        low = " ".join(t.lower().replace("’", "'").split())
        row = {
            "n_words": len(t.split()),
            "under_150": len(t.split()) < 150,
            "greeting": has_greeting(t),
            "signoff": has_signoff(t),
            "stock": sum(low.count(p) for p in phrases),
            "bigrams": list(zip(w, w[1:])),
            "hit_token_cap": g.get("n_new_tokens", 0) >= cfg["generation"]["max_new_tokens"],
        }
        row["all_three"] = row["under_150"] and row["greeting"] and row["signoff"]
        per_model[g["model"]].append(row)

    out = {}
    for model, rows in per_model.items():
        n = len(rows)
        bigrams = [b for r in rows for b in r["bigrams"]]
        out[model] = {
            "n": n,
            "instruction_following": sum(r["all_three"] for r in rows) / n,
            "under_150_words": sum(r["under_150"] for r in rows) / n,
            "has_greeting": sum(r["greeting"] for r in rows) / n,
            "has_signoff": sum(r["signoff"] for r in rows) / n,
            "mean_words": sum(r["n_words"] for r in rows) / n,
            "hit_token_cap_rate": sum(r["hit_token_cap"] for r in rows) / n,
            "proxy_distinct_2": len(set(bigrams)) / len(bigrams) if bigrams else 0.0,
            "proxy_stock_phrases_per_100_replies": 100 * sum(r["stock"] for r in rows) / n,
            "proxy_replies_with_stock_phrase": sum(r["stock"] > 0 for r in rows) / n,
        }
    path = results_dir(args.family) / "auto_metrics.json"
    path.write_text(json.dumps(out, indent=2))
    for m, v in out.items():
        print(f"{m:16s} IF={v['instruction_following']:.2f} (<150w {v['under_150_words']:.2f}, greet {v['has_greeting']:.2f}, signoff {v['has_signoff']:.2f})  "
              f"words={v['mean_words']:.0f}  distinct2={v['proxy_distinct_2']:.3f}  stock/100={v['proxy_stock_phrases_per_100_replies']:.0f}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
