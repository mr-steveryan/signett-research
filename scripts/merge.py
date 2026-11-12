"""Blend an instruct model back toward its base model.

    merged = base + alpha * (instruct - base)

Steps:
  1. Download base and instruct weights (safetensors only).
  2. Check that every tensor name and shape matches. Report and stop on any mismatch.
  3. For each alpha below 1.0, write a merged checkpoint with the instruct
     tokenizer and chat template. Alpha 1.0 is the instruct model itself, so
     it is not written; instead the formula is checked against it.
  4. Verify a sample of merged tensors against the formula.

Usage:
  uv run python scripts/merge.py --family gemma                # mergekit, falls back to torch
  uv run python scripts/merge.py --family gemma --method torch
  uv run python scripts/merge.py --family gemma --check-only
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load_config, merged_dir, results_dir  # noqa: E402

WEIGHT_PATTERNS = ["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"]
# Some repos ship a second full copy of the weights in other formats or folders.
IGNORE_PATTERNS = ["original/*", "*.bin", "*.pth", "*.gguf", "onnx/*", "flax_model*", "tf_model*"]


def fetch(repo: str) -> Path:
    return Path(snapshot_download(repo, allow_patterns=WEIGHT_PATTERNS, ignore_patterns=IGNORE_PATTERNS))


def tensor_index(model_dir: Path) -> dict[str, tuple[Path, tuple[int, ...], str]]:
    """Map tensor name -> (shard file, shape, dtype) without loading weights."""
    index = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            for name in f.keys():
                sl = f.get_slice(name)
                index[name] = (shard, tuple(sl.get_shape()), sl.get_dtype())
    return index


def check_shapes(base_idx: dict, inst_idx: dict) -> dict:
    only_base = sorted(set(base_idx) - set(inst_idx))
    only_inst = sorted(set(inst_idx) - set(base_idx))
    shape_mismatch = [
        {"tensor": k, "base": list(base_idx[k][1]), "instruct": list(inst_idx[k][1])}
        for k in sorted(set(base_idx) & set(inst_idx))
        if base_idx[k][1] != inst_idx[k][1]
    ]
    return {
        "n_tensors_base": len(base_idx),
        "n_tensors_instruct": len(inst_idx),
        "only_in_base": only_base,
        "only_in_instruct": only_inst,
        "shape_mismatches": shape_mismatch,
        "ok": not (only_base or only_inst or shape_mismatch),
    }


def lineage(base_idx: dict, inst_idx: dict, n: int = 40) -> dict:
    """How close are the two models? A real fine-tune stays close to its base.

    Weight blending only makes sense when instruct was trained FROM base, in which
    case the weights are nearly parallel (cosine close to 1). If the cosine is near
    0, the two models were trained separately and every blend will be broken.
    """
    names = [k for k in sorted(inst_idx) if len(inst_idx[k][1]) >= 2]
    cos, rel = [], []
    for name in names[:: max(1, len(names) // n)]:
        with safe_open(base_idx[name][0], framework="pt") as fb, safe_open(inst_idx[name][0], framework="pt") as fi:
            x, y = fb.get_tensor(name).float().flatten(), fi.get_tensor(name).float().flatten()
        cos.append(torch.nn.functional.cosine_similarity(x, y, dim=0).item())
        rel.append(((y - x).norm() / (x.norm() + 1e-9)).item())
    cos.sort()
    rel.sort()
    med_cos, med_rel = cos[len(cos) // 2], rel[len(rel) // 2]
    return {"tensors_sampled": len(cos), "median_cosine": med_cos, "min_cosine": cos[0], "median_relative_change": med_rel, "same_lineage": med_cos > 0.9}


def blend(b: torch.Tensor, i: torch.Tensor, alpha: float) -> torch.Tensor:
    """The formula, computed in float32 and cast back to the stored dtype."""
    if not b.dtype.is_floating_point:
        return i.clone()
    out = b.float() + alpha * (i.float() - b.float())
    return out.to(i.dtype)


def copy_instruct_side_files(inst_dir: Path, out: Path, keep_weight_index: bool) -> None:
    """Config, tokenizer and chat template always come from the instruct model.

    The shard index (model.safetensors.index.json) is copied only when the merged
    shards have the same names as the instruct shards (the PyTorch path). mergekit
    writes its own shards and its own index, which must not be overwritten.
    """
    for f in inst_dir.iterdir():
        if not f.is_file() or f.suffix == ".safetensors":
            continue
        if f.name.endswith(".safetensors.index.json") and not keep_weight_index:
            continue
        # mergekit can leave read-only copies of its own tokenizer files. Replace them.
        (out / f.name).unlink(missing_ok=True)
        shutil.copy(f, out / f.name)


def check_side_files(inst_dir: Path, out: Path) -> None:
    """Tokenizer, chat template and config in the merged folder must be byte-identical to instruct."""
    for f in inst_dir.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and not f.name.endswith(".safetensors.index.json"):
            if not (out / f.name).exists() or (out / f.name).read_bytes() != f.read_bytes():
                raise RuntimeError(f"{f.name} in the merged folder is not the instruct model's file")


def merge_torch(base_idx: dict, inst_dir: Path, alpha: float, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for shard in sorted(inst_dir.glob("*.safetensors")):
        merged = {}
        with safe_open(shard, framework="pt") as fi:
            meta = fi.metadata() or {"format": "pt"}
            for name in fi.keys():
                with safe_open(base_idx[name][0], framework="pt") as fb:
                    merged[name] = blend(fb.get_tensor(name), fi.get_tensor(name), alpha)
        save_file(merged, out / shard.name, metadata=meta)
        del merged
    copy_instruct_side_files(inst_dir, out, keep_weight_index=True)


def merge_mergekit(base_dir: Path, inst_dir: Path, alpha: float, out: Path) -> None:
    """Linear merge with weights (1 - alpha) on base and alpha on instruct."""
    cfg = {
        "merge_method": "linear",
        "models": [
            {"model": str(base_dir), "parameters": {"weight": round(1.0 - alpha, 6)}},
            {"model": str(inst_dir), "parameters": {"weight": alpha}},
        ],
        "parameters": {"normalize": False},
        "dtype": "float32",
        "out_dtype": "bfloat16",
        # No tokenizer_source: it makes mergekit resize the embedding matrix to the
        # tokenizer's token count. The instruct tokenizer files are copied below instead.
    }
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out.parent / f"{out.name}.mergekit.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    exe = Path(sys.executable).parent / "mergekit-yaml"
    subprocess.run([str(exe), str(cfg_path), str(out), "--allow-crimes"], check=True)
    copy_instruct_side_files(inst_dir, out, keep_weight_index=False)


VERIFY_TOL = 1e-2  # allowed difference, relative to the largest value in the tensor


def verify(base_idx: dict, inst_idx: dict, out: Path, alpha: float, n: int = 24) -> float:
    """Check the merged checkpoint against the formula.

    Every tensor must exist with the right shape. A sample of tensors (always
    including the largest one, normally the embeddings) is compared value by value.
    Returns the worst relative difference and raises if it is above VERIFY_TOL.
    """
    out_idx = tensor_index(out)
    missing = set(inst_idx) - set(out_idx)
    extra = set(out_idx) - set(inst_idx)
    if missing or extra:
        raise RuntimeError(f"merged checkpoint tensor names differ: {len(missing)} missing, {len(extra)} extra, e.g. {sorted(missing | extra)[:3]}")
    bad_shape = [k for k in inst_idx if out_idx[k][1] != inst_idx[k][1]]
    if bad_shape:
        k = bad_shape[0]
        raise RuntimeError(f"{len(bad_shape)} merged tensors have the wrong shape, e.g. {k}: {out_idx[k][1]} vs {inst_idx[k][1]}")
    check_side_files(next(iter(inst_idx.values()))[0].parent, out)
    names = sorted(inst_idx)
    largest = max(names, key=lambda k: math.prod(inst_idx[k][1]))
    sample = sorted(set(names[:: max(1, len(names) // n)]) | {largest})
    worst = 0.0
    for name in sample:
        with safe_open(base_idx[name][0], framework="pt") as fb, safe_open(inst_idx[name][0], framework="pt") as fi, safe_open(out_idx[name][0], framework="pt") as fo:
            want = blend(fb.get_tensor(name), fi.get_tensor(name), alpha).float()
            got = fo.get_tensor(name).float()
            rel = (want - got).abs().max().item() / (want.abs().max().item() + 1e-8)
            worst = max(worst, rel)
            if rel > VERIFY_TOL:
                raise RuntimeError(f"merged tensor {name} differs from the formula by {rel:.3g} (relative), above {VERIFY_TOL}")
    return worst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--method", choices=["auto", "mergekit", "torch"], default="auto")
    ap.add_argument("--alphas", type=float, nargs="*", help="override the config alphas")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--require-lineage", action="store_true", help="stop if instruct does not look like a fine-tune of base")
    ap.add_argument("--force", action="store_true", help="rebuild existing merged checkpoints")
    args = ap.parse_args()

    cfg = load_config(args.family)
    print(f"Fetching {cfg['base']} and {cfg['instruct']}")
    base_dir, inst_dir = fetch(cfg["base"]), fetch(cfg["instruct"])
    base_idx, inst_idx = tensor_index(base_dir), tensor_index(inst_dir)

    report = check_shapes(base_idx, inst_idx)
    report.update(base=cfg["base"], instruct=cfg["instruct"])
    rdir = results_dir(args.family)
    print(f"Shape check: {report['n_tensors_base']} base tensors, {report['n_tensors_instruct']} instruct tensors, ok={report['ok']}")
    if not report["ok"]:
        (rdir / "shape_check.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({k: report[k][:10] for k in ("only_in_base", "only_in_instruct", "shape_mismatches")}, indent=2))
        sys.exit("Shape mismatch between base and instruct. Not merging. See results/<family>/shape_check.json")

    # Sanity check for alpha 1.0: the formula must give back the instruct weights.
    names = sorted(inst_idx)
    worst = 0.0
    for name in names[:: max(1, len(names) // 12)]:
        with safe_open(base_idx[name][0], framework="pt") as fb, safe_open(inst_idx[name][0], framework="pt") as fi:
            i = fi.get_tensor(name)
            worst = max(worst, (blend(fb.get_tensor(name), i, 1.0).float() - i.float()).abs().max().item())
    report["alpha_1.0_max_abs_diff_vs_instruct"] = worst
    print(f"Alpha 1.0 check: max abs difference from instruct = {worst:.3g}")

    lin = lineage(base_idx, inst_idx)
    report["lineage"] = lin
    print(f"Lineage check: median cosine(base, instruct) = {lin['median_cosine']:.3f}, median relative change = {lin['median_relative_change']:.3f}")
    if not lin["same_lineage"]:
        print("WARNING: instruct does not look like a fine-tune of base (cosine well below 1). "
              "Blends of these two models are not meaningful and will likely produce broken text.")
        if args.require_lineage:
            (rdir / "shape_check.json").write_text(json.dumps(report, indent=2))
            sys.exit("Stopping because --require-lineage is set.")

    report["merges"] = []
    if not args.check_only:
        for alpha in [float(a) for a in (args.alphas or cfg["alphas"])]:
            if alpha == 1.0:
                continue
            out = merged_dir(args.family, alpha)
            diff = None
            if out.exists() and any(out.glob("*.safetensors")) and not args.force:
                # An existing checkpoint is only reused if it still passes verification.
                try:
                    diff = verify(base_idx, inst_idx, out, alpha)
                    method = "existing"
                    print(f"alpha {alpha}: already merged at {out.relative_to(ROOT)}")
                except RuntimeError as e:
                    print(f"alpha {alpha}: existing checkpoint failed verification ({e}). Rebuilding.")
            if diff is None:
                shutil.rmtree(out, ignore_errors=True)
                method = None
                if args.method in ("auto", "mergekit"):
                    try:
                        merge_mergekit(base_dir, inst_dir, alpha, out)
                        diff = verify(base_idx, inst_idx, out, alpha)
                        method = "mergekit"
                    except Exception as e:  # noqa: BLE001
                        if args.method == "mergekit":
                            raise
                        print(f"alpha {alpha}: mergekit failed or produced a wrong result ({type(e).__name__}: {e}). Falling back to the PyTorch merge.")
                        shutil.rmtree(out, ignore_errors=True)
                        method = f"torch (mergekit failed: {type(e).__name__}: {str(e)[:200]})"
                if method is None or method.startswith("torch ("):
                    method = method or "torch"
                    merge_torch(base_idx, inst_dir, alpha, out)
                    diff = verify(base_idx, inst_idx, out, alpha)
            print(f"alpha {alpha}: method={method}, worst relative difference from formula on sampled tensors = {diff:.3g}")
            report["merges"].append({"alpha": alpha, "method": method, "max_rel_diff_vs_formula": diff, "path": str(out.relative_to(ROOT))})

    (rdir / "shape_check.json").write_text(json.dumps(report, indent=2))
    print(f"Wrote {(rdir / 'shape_check.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
