"""Shared helpers: config loading, the list of model runs, paths, devices."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(family: str) -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / f"{family}.yaml").read_text())
    cfg.update(yaml.safe_load((ROOT / "configs" / "shared.yaml").read_text()))
    return cfg


@dataclass
class Run:
    key: str        # short id used on the command line, e.g. a0.8, sft, base
    model: str      # full name stored in outputs, e.g. olmo-a0.8
    stage: str      # base | sft | dpo | final | blend
    alpha: float | None
    source: str     # HF repo id or local path to load from
    chat: bool      # True if the model is prompted through the chat template


def merged_dir(family: str, alpha: float) -> Path:
    return ROOT / "outputs" / "merged" / f"{family}-a{alpha:.1f}"


def runs_for(cfg: dict) -> list[Run]:
    fam = cfg["family"]
    runs: list[Run] = []
    if cfg.get("include_base"):
        runs.append(Run("base", f"{fam}-base", "base", 0.0, cfg["base"], chat=False))
    for stage, repo in (cfg.get("stages") or {}).items():
        runs.append(Run(stage, f"{fam}-{stage}", stage, None, repo, chat=True))
    for a in cfg["alphas"]:
        a = float(a)
        if a == 1.0:
            # alpha 1.0 is the instruct model itself: base + 1.0 * (instruct - base).
            runs.append(Run("a1.0", f"{fam}-a1.0", "final", 1.0, cfg["instruct"], chat=True))
        else:
            runs.append(Run(f"a{a:.1f}", f"{fam}-a{a:.1f}", "blend", a, str(merged_dir(fam, a)), chat=True))
    return runs


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def out_dir(family: str) -> Path:
    d = ROOT / "outputs" / family
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir(family: str) -> Path:
    d = ROOT / "results" / family
    d.mkdir(parents=True, exist_ok=True)
    return d
