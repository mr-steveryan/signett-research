"""Generate support replies for every model run in a family.

System prompt = the store policy. User message = the customer email plus the
instruction suffix. 3 samples per email, each with its own fixed seed.

The base model has no chat template, so it gets a plain-text version of the
same prompt (decision D-1). Its outputs are not directly comparable.

Output: outputs/<family>/generations.jsonl with one row per sample:
  model, stage, alpha, email_id, sample_id, seed, text
The script is resumable: rows already in the file are skipped.

Usage:
  uv run python scripts/generate.py --family gemma
  uv run python scripts/generate.py --family gemma --models a1.0 a0.8 --limit 2
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, Run, append_jsonl, load_config, out_dir, pick_device, read_jsonl, runs_for  # noqa: E402

PLAIN_TEMPLATE = """{policy}

---

Customer email:

{email}

{suffix}

Reply from Fernhill Goods Support:

"""


def email_text(e: dict) -> str:
    return f"Subject: {e['subject']}\n\n{e['email']}"


def trim_base_output(text: str) -> str:
    """The base model has no end-of-turn signal and keeps writing new emails after its
    reply. Keep only the first reply: cut at the first separator line or new email header."""
    kept = []
    for line in text.splitlines():
        if line.strip() == "---" or line.strip().lower().startswith(("customer email:", "reply from fernhill")):
            break
        kept.append(line)
    return "\n".join(kept).strip()


def build_inputs(tok, run: Run, policy: str, e: dict, suffix: str, device: str):
    user = f"{email_text(e)}\n\n{suffix}"
    if run.chat:
        messages = [{"role": "system", "content": policy}, {"role": "user", "content": user}]
        enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    else:
        enc = tok(PLAIN_TEMPLATE.format(policy=policy, email=email_text(e), suffix=suffix), return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--models", nargs="*", help="run keys, e.g. a1.0 a0.8 sft base (default: all)")
    ap.add_argument("--limit", type=int, help="only the first N emails (smoke test)")
    ap.add_argument("--out", help="output file (default outputs/<family>/generations.jsonl)")
    args = ap.parse_args()

    cfg = load_config(args.family)
    g = cfg["generation"]
    policy = (ROOT / "data" / "policy.md").read_text().strip()
    emails = read_jsonl(ROOT / "data" / "emails.jsonl")
    if args.limit:
        emails = emails[: args.limit]
    out_path = Path(args.out) if args.out else out_dir(args.family) / "generations.jsonl"
    # Fingerprint of everything that shapes a reply. Rows made under different
    # settings must never be mixed into one file.
    cfg_hash = hashlib.sha1(json.dumps([g, policy, PLAIN_TEMPLATE, [(e["id"], e["subject"], e["email"]) for e in read_jsonl(ROOT / "data" / "emails.jsonl")]], sort_keys=True).encode()).hexdigest()[:12]
    existing = read_jsonl(out_path)
    stale = {r["model"] for r in existing if r.get("cfg_hash") != cfg_hash}
    if stale:
        sys.exit(f"{out_path} holds rows made with different settings, policy or emails (models: {sorted(stale)}). Move that file aside before generating again.")
    done = {(r["model"], r["email_id"], r["sample_id"]) for r in existing}
    device = pick_device()
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    all_emails = read_jsonl(ROOT / "data" / "emails.jsonl")
    email_index = {e["id"]: i for i, e in enumerate(all_emails)}

    runs = [r for r in runs_for(cfg) if not args.models or r.key in args.models]
    for run in runs:
        todo = [(e, s) for e in emails for s in range(g["samples_per_email"]) if (run.model, e["id"], s) not in done]
        if not todo:
            print(f"{run.model}: nothing to do")
            continue
        print(f"{run.model}: loading {run.source} on {device} ({len(todo)} samples to generate)")
        # Merged checkpoints carry a copy of the instruct tokenizer and chat template.
        tok = AutoTokenizer.from_pretrained(run.source)
        model = AutoModelForCausalLM.from_pretrained(run.source, dtype=dtype).to(device).eval()
        t0, n_tokens = time.time(), 0
        for n, (e, s) in enumerate(todo, 1):
            seed = g["base_seed"] + 10 * email_index[e["id"]] + s
            torch.manual_seed(seed)
            inputs = build_inputs(tok, run, policy, e, g["user_suffix"], device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=g["temperature"],
                    top_p=g["top_p"],
                    top_k=0,
                    max_new_tokens=g["max_new_tokens"],
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                )
            new = out[0, inputs["input_ids"].shape[1]:]
            n_tokens += len(new)
            raw = tok.decode(new, skip_special_tokens=True).strip()
            text = raw if run.chat else trim_base_output(raw)
            append_jsonl(out_path, {
                "model": run.model, "stage": run.stage, "alpha": run.alpha,
                "email_id": e["id"], "sample_id": s, "seed": seed, "cfg_hash": cfg_hash,
                "n_new_tokens": len(new),
                "text": text,
                **({} if run.chat else {"raw_text": raw}),
            })
            if n % 20 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)}  {n_tokens / el:.1f} tok/s  {el / 60:.1f} min")
        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
