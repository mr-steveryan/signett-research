"""Merge rater CSVs with the answer key and report the human results.

Reads   outputs/<family>/ratings/*.csv   and   outputs/<family>/rating_key/key.json
Writes  results/<family>/human.json

Reports, per model:
  - mean rank (1 = most human and warm)
  - win rate against the final instruct model (alpha 1.0): the share of
    (rater, email) pairs in which the model was ranked better than final
  - a two-sided exact sign test of that win rate against 50%, with Holm correction
Plus a Friedman test across all models.

Caveat written into the output: (rater, email) pairs are treated as independent.
The same rater judges many emails, so the p-values are somewhat optimistic.

Pipeline testing only:
  uv run python scripts/analyze.py --family gemma --make-dummy 3
    writes random rankings to outputs/<family>/ratings_DUMMY/ (never mixed with real ones)
  uv run python scripts/analyze.py --family gemma --dummy
    analyzes the DUMMY ratings and writes results/<family>/human_DUMMY.json

Usage:
  uv run python scripts/analyze.py --family gemma
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from common import out_dir, results_dir  # noqa: E402


def make_dummy(family: str, n_raters: int) -> None:
    key = json.loads((out_dir(family) / "rating_key" / "key.json").read_text())
    d = out_dir(family) / "ratings_DUMMY"
    d.mkdir(exist_ok=True)
    rng = random.Random(0)
    for r in range(n_raters):
        form = r % len(key["forms"])
        with open(d / f"DUMMY_rater{r + 1}_form{form + 1}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rater", "study", "build", "form", "email_id", "label", "rank", "comment"])
            for eid in key["forms"][form]:
                labels = sorted(key["key"][eid])
                ranks = list(range(1, len(labels) + 1))
                rng.shuffle(ranks)
                for lab, rank in zip(labels, ranks):
                    w.writerow([f"DUMMY{r + 1}", key["study"], key["build"], form + 1, eid, lab, rank, "DUMMY random ranking"])
    print(f"Wrote {n_raters} DUMMY rater files to {d}. These are random numbers, not human judgments.")


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[k]))
        out[k] = running
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--make-dummy", type=int, metavar="N")
    ap.add_argument("--dummy", action="store_true", help="analyze ratings_DUMMY/ instead of ratings/")
    args = ap.parse_args()
    fam = args.family
    if args.make_dummy:
        make_dummy(fam, args.make_dummy)
        return

    key = json.loads((out_dir(fam) / "rating_key" / "key.json").read_text())
    final = f"{fam}-a1.0"
    folder = out_dir(fam) / ("ratings_DUMMY" if args.dummy else "ratings")
    files = sorted(folder.glob("*.csv"))
    if not args.dummy:
        files = [f for f in files if "DUMMY" not in f.name.upper()]
    if not files:
        sys.exit(f"No rater CSVs in {folder}.")

    # blocks[(rater, email_id)] = {model: rank}
    blocks: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    comments, skipped = [], 0
    for path in files:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["build"] != key["build"] or row["study"] != key["study"]:
                    sys.exit(f"{path.name} was made with page {row['study']}/{row['build']}, but the key is {key['study']}/{key['build']}. Do not mix builds.")
                if not row["rank"].strip():
                    skipped += 1
                    continue
                model = key["key"][row["email_id"]][row["label"]]
                # One file is one rater, so two people with the same initials stay separate.
                rater = f"{row['rater'].strip().lower()} [{path.stem}]"
                blocks[(rater, row["email_id"])][model] = int(row["rank"])
                if row["comment"].strip():
                    comments.append({"rater": row["rater"], "email_id": row["email_id"], "comment": row["comment"].strip()})
    models = key["models"]
    complete = {k: v for k, v in blocks.items() if len(v) == len(models) and len(set(v.values())) == len(models)}
    dropped = len(blocks) - len(complete)
    if not complete:
        sys.exit("No complete rankings found.")

    per_model, raw_p = {}, {}
    for m in models:
        ranks = [b[m] for b in complete.values()]
        entry = {"mean_rank": sum(ranks) / len(ranks), "n_rankings": len(ranks)}
        if m != final and final in models:
            wins = sum(b[m] < b[final] for b in complete.values())
            n = len(complete)
            entry.update(wins_vs_final=wins, comparisons=n, win_rate_vs_final=wins / n)
            raw_p[m] = stats.binomtest(wins, n, 0.5, alternative="two-sided").pvalue
            entry["sign_test_p"] = raw_p[m]
            ci = stats.binomtest(wins, n, 0.5).proportion_ci(confidence_level=0.95, method="wilson")
            entry["win_rate_ci95"] = [ci.low, ci.high]
        per_model[m] = entry
    for m, p in holm(raw_p).items():
        per_model[m]["sign_test_p_holm"] = p
        per_model[m]["meets_60pct_preference"] = per_model[m]["win_rate_vs_final"] >= 0.60

    friedman = None
    if len(models) >= 3 and len(complete) >= 2:
        res = stats.friedmanchisquare(*[[b[m] for b in complete.values()] for m in models])
        friedman = {"statistic": res.statistic, "p": res.pvalue}

    seen = set()
    unique_comments = [c for c in comments if not ((c["rater"], c["email_id"]) in seen or seen.add((c["rater"], c["email_id"])))]
    out = {
        "DUMMY_DATA": bool(args.dummy),
        "family": fam,
        "n_raters": len({r for r, _ in complete}),
        "n_emails": len({e for _, e in complete}),
        "n_complete_rankings": len(complete),
        "n_incomplete_rankings_dropped": dropped,
        "n_blank_rank_cells": skipped,
        "per_model": per_model,
        "friedman": friedman,
        "caveat": "Each (rater, email) pair is treated as independent. Raters judge many emails, so p-values are somewhat optimistic.",
        "comments": unique_comments,
    }
    path = results_dir(fam) / ("human_DUMMY.json" if args.dummy else "human.json")
    path.write_text(json.dumps(out, indent=2))
    tag = "  [DUMMY DATA, NOT A RESULT]" if args.dummy else ""
    print(f"{out['n_raters']} raters, {out['n_emails']} emails, {len(complete)} complete rankings{tag}")
    for m, e in sorted(per_model.items(), key=lambda kv: kv[1]["mean_rank"]):
        extra = f"  win vs final {e['win_rate_vs_final']:.0%} (p={e['sign_test_p']:.3f}, Holm {e['sign_test_p_holm']:.3f})" if "win_rate_vs_final" in e else "  (reference)"
        print(f"  {m:16s} mean rank {e['mean_rank']:.2f}{extra}")
    if friedman:
        print(f"  Friedman chi2={friedman['statistic']:.2f}, p={friedman['p']:.4f}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
