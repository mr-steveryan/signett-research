"""Run a model family's GPU steps on Modal with one command.

    uv run --with modal modal run --detach scripts/modal_run.py::main --family olmo

What it does on a rented L40S GPU (48 GB):
  1. merge.py   shape check, lineage check (stops if instruct is not a fine-tune of base), blends
  2. generate.py  all runs for the family
  3. gsm8k.py     100 problems per run
Everything is written to a persistent Modal volume after each step, so a crashed
or timed-out run resumes where it stopped when you run the same command again.

Then pull the small result files back to this repo:

    uv run --with modal modal run scripts/modal_run.py::fetch --family olmo

One-time setup (yours to do, it needs your account):
    uv run --with modal modal setup

Cost: billed per second, see Project_Log.md for the quote. The function has a hard
6 hour timeout, so the worst case is bounded.

Gated models (Llama) also need a Modal secret named "huggingface" holding HF_TOKEN.
OLMo is not gated and needs no secret.

STATUS: written against the Modal docs as read on 2026-11-12. Not yet executed.
"""
from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
REMOTE = "/root/signett"
VOL = "/vol"
SKIP = ("anthropic", "matplotlib", "python-dotenv")  # not needed on the GPU box
# Modal re-imports this file inside the container, where pyproject.toml does not exist.
# The image is built from the local side only, so the container needs no deps list.
deps = [d for d in tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"] if not d.startswith(SKIP)] if modal.is_local() else []

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .uv_pip_install(*deps)
    .env({"HF_HOME": f"{VOL}/hf", "HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(ROOT / "configs"), remote_path=f"{REMOTE}/configs")
    .add_local_dir(str(ROOT / "data"), remote_path=f"{REMOTE}/data")
    .add_local_dir(str(ROOT / "prompts"), remote_path=f"{REMOTE}/prompts")
    .add_local_dir(str(ROOT / "scripts"), remote_path=f"{REMOTE}/scripts")
)
app = modal.App("signett")
volume = modal.Volume.from_name("signett", create_if_missing=True)
GATED = {"llama"}


def _link_outputs() -> None:
    """outputs/ and results/ live on the volume so they survive the container."""
    for name in ("outputs", "results"):
        target = Path(VOL) / name
        target.mkdir(parents=True, exist_ok=True)
        link = Path(REMOTE) / name
        if not link.exists():
            link.symlink_to(target)


def _pipeline(family: str) -> None:
    _link_outputs()
    steps = [
        ["python", "scripts/merge.py", "--family", family, "--require-lineage"],
        ["python", "scripts/generate.py", "--family", family],
        ["python", "scripts/gsm8k.py", "--family", family, "--batch-size", "16"],
    ]
    for cmd in steps:
        print(">>>", " ".join(cmd), flush=True)
        try:
            subprocess.run(cmd, cwd=REMOTE, check=True)
        finally:
            volume.commit()  # keep partial progress even when a step fails


COMMON = dict(image=image, gpu="L40S", cpu=8, memory=49152, timeout=6 * 60 * 60, volumes={VOL: volume})


@app.function(**COMMON)
def run_open(family: str) -> None:
    _pipeline(family)


@app.function(**COMMON, secrets=[modal.Secret.from_name("huggingface")])
def run_gated(family: str) -> None:
    _pipeline(family)


@app.function(image=image, volumes={VOL: volume}, timeout=600)
def collect(family: str) -> dict[str, bytes]:
    """Small result files only. Weights and merged checkpoints stay on the volume."""
    out = {}
    for rel in (f"outputs/{family}/generations.jsonl", f"results/{family}/shape_check.json", f"results/{family}/gsm8k.json"):
        p = Path(VOL) / rel
        if p.exists():
            out[rel] = p.read_bytes()
    return out


@app.local_entrypoint()
def main(family: str = "olmo"):
    (run_gated if family in GATED else run_open).remote(family)
    print(f"GPU steps finished for {family}. Now run: modal run scripts/modal_run.py::fetch --family {family}")


@app.local_entrypoint()
def fetch(family: str = "olmo"):
    files = collect.remote(family)
    if not files:
        print("Nothing on the volume yet.")
    for rel, data in files.items():
        dest = ROOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"wrote {rel} ({len(data) / 1e6:.2f} MB)")
