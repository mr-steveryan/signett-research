"""Build results/summary.md and the two charts per model family.

Reads whatever exists in results/<family>/ (auto_metrics.json, judge.json,
gsm8k.json, human.json) and leaves a dash where a number has not been measured.
DUMMY human ratings are never used here.

Charts (per family):
  results/<family>/voice_vs_accuracy.png   one small panel per measure, alpha on the x axis
  results/<family>/voice_by_stage.png      one small panel per voice measure, training stage on the x axis

The plain-English answers are hand-written in results/answers.md and included as is.

Usage:
  uv run python scripts/summarize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load_config, runs_for  # noqa: E402

FAMILIES = ["olmo", "llama", "gemma"]
TITLES = {"olmo": "OLMo 3 7B (main)", "llama": "Llama 3.1 8B (replication)", "gemma": "Gemma 3 1B (pipeline test only)"}
SURFACE, INK, INK2, GRID, BLUE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
STAGE_ORDER = ["base", "sft", "dpo", "final"]
STAGE_LABEL = {"base": "Base", "sft": "SFT", "dpo": "DPO", "final": "Final"}


def load(family: str, name: str) -> dict:
    p = ROOT / "results" / family / name
    return json.loads(p.read_text()) if p.exists() else {}


def collect(family: str) -> list[dict]:
    cfg = load_config(family)
    auto, judge, gsm, human = (load(family, n) for n in ("auto_metrics.json", "judge.json", "gsm8k.json", "human.json"))
    hp = human.get("per_model", {})
    rows = []
    for run in runs_for(cfg):
        m = run.model
        if not any(m in d for d in (auto, judge, gsm, hp)):
            continue
        a, g = auto.get(m, {}), gsm.get(m, {})
        rows.append({
            "family": family, "model": m, "stage": run.stage, "alpha": run.alpha, "chat": run.chat,
            "human_rank": hp.get(m, {}).get("mean_rank"),
            "win_rate": hp.get(m, {}).get("win_rate_vs_final"),
            "win_p": hp.get(m, {}).get("sign_test_p_holm"),
            "accuracy": judge.get(m, {}).get("policy_accuracy"),
            "judge_missing": judge.get(m, {}).get("n_missing", 0),
            "instr": a.get("instruction_following"),
            "gsm8k": g.get("flexible"), "gsm8k_ci": g.get("flexible_ci95"),
            "distinct2": a.get("proxy_distinct_2"), "stock": a.get("proxy_stock_phrases_per_100_replies"),
        })
    return rows


def pct(v, digits=0):
    return "-" if v is None else f"{100 * v:.{digits}f}%"


def num(v, digits=2):
    return "-" if v is None else f"{v:.{digits}f}"


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def panel_line(ax, title, xs, ys, fmt):
    style(ax, title)
    ax.set_xticks(xs)
    ax.set_xlim(min(xs) - 0.06, max(xs) + 0.06)
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if not pts:
        ax.text(0.5, 0.5, "not measured yet", transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=9)
        ax.set_yticks([])
        return
    px, py = zip(*pts)
    ax.plot(px, py, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, clip_on=False, zorder=3)
    # Values start at zero and never go below it. Leave headroom for the labels.
    ax.set_ylim(0, max(py) * 1.25 or 1)
    for x, y in pts:
        ax.annotate(fmt(y), (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=INK,
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none"), zorder=4)
    # Tick labels use the same unit as the point labels.
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v)))
    ax.set_xlabel("alpha (1.0 = final instruct model)", fontsize=8, color=INK2)


def panel_bar(ax, title, labels, ys, fmt):
    style(ax, title)
    if all(y is None for y in ys):
        ax.text(0.5, 0.5, "not measured yet", transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=9)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks([])
        return
    vals = [y or 0 for y in ys]
    ax.bar(range(len(labels)), vals, width=0.5, color=BLUE)
    for i, y in enumerate(ys):
        ax.annotate(fmt(y) if y is not None else "n/a", (i, y or 0), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, max(vals) * 1.2 or 1)


def charts(family: str, rows: list[dict]) -> list[str]:
    out = []
    rdir = ROOT / "results" / family
    blends = sorted([r for r in rows if r["chat"] and r["alpha"] is not None], key=lambda r: r["alpha"])
    if blends:
        xs = [r["alpha"] for r in blends]
        panels = [
            ("Human preference: win rate vs final", "win_rate", lambda v: f"{100 * v:.0f}%"),
            ("Human mean rank (lower is better)", "human_rank", lambda v: f"{v:.2f}"),
            ("Policy accuracy (LLM judge)", "accuracy", lambda v: f"{100 * v:.0f}%"),
            ("Instruction-following", "instr", lambda v: f"{100 * v:.0f}%"),
            ("GSM8K, 100 problems", "gsm8k", lambda v: f"{100 * v:.0f}%"),
            ("PROXY: distinct-2 word variety", "distinct2", lambda v: f"{v:.2f}"),
            ("PROXY: stock phrases per 100 replies", "stock", lambda v: f"{v:.0f}"),
        ]
        fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), facecolor=SURFACE)
        for ax, (title, key, fmt) in zip(axes.flat, panels):
            panel_line(ax, title, xs, [r[key] for r in blends], fmt)
        axes.flat[-1].axis("off")
        fig.suptitle(f"Voice versus accuracy across alphas: {TITLES[family]}", fontsize=13, color=INK, x=0.012, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
        p = rdir / "voice_vs_accuracy.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        out.append(p.name)
    staged = {r["stage"]: r for r in rows if r["stage"] in STAGE_ORDER}
    if len(staged) >= 2:
        order = [s for s in STAGE_ORDER if s in staged]
        labels = [STAGE_LABEL[s] for s in order]
        panels = [
            ("Human mean rank (lower is better; Base not rated)", "human_rank", lambda v: f"{v:.2f}"),
            ("PROXY: distinct-2 word variety", "distinct2", lambda v: f"{v:.2f}"),
            ("PROXY: stock phrases per 100 replies", "stock", lambda v: f"{v:.0f}"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), facecolor=SURFACE)
        for ax, (title, key, fmt) in zip(axes, panels):
            panel_bar(ax, title, labels, [staged[s][key] for s in order], fmt)
        fig.suptitle(f"Voice across training stages: {TITLES[family]}", fontsize=13, color=INK, x=0.012, ha="left")
        fig.text(0.012, 0.01, "Base has no chat template and was prompted with plain text, so it is not directly comparable.", fontsize=8, color=INK2)
        fig.tight_layout(rect=(0, 0.04, 1, 0.92))
        p = rdir / "voice_by_stage.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        out.append(p.name)
    return out


def success_lines(rows: list[dict]) -> list[str]:
    final = next((r for r in rows if r["stage"] == "final"), None)
    lines = []
    for r in rows:
        if r["stage"] != "blend" or final is None:
            continue
        drops = {k: round((final[k] - r[k]) * 100, 6) for k in ("accuracy", "instr", "gsm8k") if final[k] is not None and r[k] is not None}
        missing = [k for k in ("accuracy", "instr", "gsm8k") if k not in drops]
        pref = r["win_rate"]
        parts = [f"preferred over final in {pct(pref)} of comparisons" if pref is not None else "human preference not measured"]
        parts += [f"{k} drop {v:+.1f} pts" for k, v in drops.items()]
        if any(v > 5 for v in drops.values()) or (pref is not None and pref < 0.60):
            verdict = "does not meet the success bar"
        elif pref is None or missing:
            verdict = "cannot be judged yet"
        else:
            verdict = "MEETS the success bar" if pref >= 0.60 and all(v <= 5 for v in drops.values()) else "does not meet the success bar"
        lines.append(f"- `{r['model']}`: {'; '.join(parts)}. Verdict: {verdict}.")
    return lines


def main() -> None:
    md = ["# Signett results summary", ""]
    answers = ROOT / "results" / "answers.md"
    if answers.exists():
        md += [answers.read_text().strip(), ""]
    for family in FAMILIES:
        rows = collect(family)
        if not rows:
            continue
        human = load(family, "human.json")
        agreement = load(family, "judge_agreement.json")
        md += [f"## {TITLES[family]}", ""]
        md += ["| Model | Stage | Alpha | Human mean rank | Win rate vs final | Policy accuracy | Instruction-following | GSM8K (95% CI) | PROXY distinct-2 | PROXY stock phrases per 100 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            ci = f" ({100 * r['gsm8k_ci'][0]:.0f} to {100 * r['gsm8k_ci'][1]:.0f})" if r["gsm8k_ci"] else ""
            win = pct(r["win_rate"]) + (f" (p={r['win_p']:.3f})" if r["win_p"] is not None else "")
            md.append(f"| `{r['model']}` | {r['stage']} | {'-' if r['alpha'] is None else r['alpha']} | {num(r['human_rank'])} | {win if r['win_rate'] is not None else '-'} | {pct(r['accuracy'], 1)} | {pct(r['instr'], 1)} | {pct(r['gsm8k'])}{ci} | {num(r['distinct2'], 3)} | {num(r['stock'], 1)} |")
        md += ["", "Notes:", ""]
        lin = load(family, "shape_check.json").get("lineage")
        if lin and not lin["same_lineage"]:
            md.append(f"- **WARNING: the blends for this family are not meaningful.** The instruct weights are not a fine-tune of the base weights (median cosine similarity {lin['median_cosine']:.2f}; a real fine-tune is close to 1.0), so blended models output broken text. Read the blend rows as a pipeline test only.")
        elif lin:
            md.append(f"- Lineage check passed: median cosine similarity between base and instruct weights is {lin['median_cosine']:.3f}.")
        md.append(f"- Human ratings: {human['n_raters']} raters, {human['n_complete_rankings']} complete rankings. p-values are Holm-corrected sign tests." if human else "- Human ratings: not collected yet. The human columns are blank.")
        md.append(f"- Judge check: a human agreed with the LLM judge on {100 * agreement['agreement_rate']:.0f}% of {agreement['n_items']} hand-checked checklist items (Cohen's kappa {agreement['cohens_kappa']:.2f})." if agreement else "- Judge check: the 10% human hand-check has not been done yet, so policy accuracy is unverified.")
        gaps = [f"`{r['model']}` ({r['judge_missing']})" for r in rows if r["judge_missing"]]
        if gaps:
            md.append("- WARNING: the judge returned no verdict for some replies, so these accuracy figures cover fewer replies: " + ", ".join(gaps) + ".")
        md.append("- A dash means not measured. Base is prompted with plain text (no chat template) and is not directly comparable.")
        md.append("- distinct-2 and stock phrase counts are automatic PROXIES for voice, not measurements of it.")
        md.append("- GSM8K uses 100 problems, so its margin of error is about 9 points. A 5 point difference is within noise.")
        sl = success_lines(rows)
        if sl:
            md += ["", "Success bar (preferred over final in at least 60% of comparisons, with a drop of 5 points or less on accuracy, instruction-following and GSM8K):", ""] + sl
        for name in charts(family, rows):
            md += ["", f"![{name}]({family}/{name})"]
        md.append("")
    (ROOT / "results" / "summary.md").write_text("\n".join(md))
    print("Wrote results/summary.md")


if __name__ == "__main__":
    main()
