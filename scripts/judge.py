"""Policy accuracy: an LLM judge scores each reply against its email's checklist.

Score for one reply = share of checklist items the judge marks as met.

Commands:
  uv run python scripts/judge.py --family gemma estimate     # count tokens, print cost, spend nothing
  uv run python scripts/judge.py --family gemma run          # submit, wait, write outputs/<family>/judge.jsonl
  uv run python scripts/judge.py --family gemma human-sheet  # write the blind 10% hand-check sheet
  uv run python scripts/judge.py --family gemma agreement    # compare the filled sheet with the judge

`run` refuses to start if the estimate is above judge.max_cost_usd in
configs/shared.yaml, unless --yes-over-budget is passed.

Credentials: ANTHROPIC_API_KEY from .env, or an `ant auth login` profile.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, append_jsonl, load_config, out_dir, read_jsonl, results_dir  # noqa: E402

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "met": {"type": "boolean"},
                    "evidence": {"type": "string"},
                },
                "required": ["index", "met", "evidence"],
                "additionalProperties": False,
            },
        },
        "policy_violation": {"type": "boolean"},
    },
    "required": ["items", "policy_violation"],
    "additionalProperties": False,
}


def row_id(g: dict) -> str:
    return f"{g['model']}__{g['email_id']}__s{g['sample_id']}"


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def usage_cost(usage: dict, model: str, jcfg: dict, batch: bool) -> float:
    """Measured cost of one judged reply. Cache writes cost 1.25x input, cache reads 0.1x."""
    in_price, out_price = jcfg["prices"][model]
    tokens_in = usage["input"] + 1.25 * usage.get("cache_write", 0) + 0.1 * usage.get("cache_read", 0)
    return (0.5 if batch else 1.0) * (tokens_in * in_price + usage["output"] * out_price) / 1e6


def spent_so_far(jcfg: dict) -> float:
    """Measured judge spend across every family, from the usage stored with each verdict."""
    total = 0.0
    for path in (ROOT / "outputs").glob("*/judge.jsonl"):
        for r in read_jsonl(path):
            if "usage" in r and r.get("judge_model") in jcfg["prices"]:
                total += usage_cost(r["usage"], r["judge_model"], jcfg, r.get("batch", True))
    return total


def build_params(jcfg: dict, model: str, rubric: str, policy: str, email: dict, reply: str) -> dict:
    checklist = "\n".join(f"{i}. {item}" for i, item in enumerate(email["checklist"]))
    user = (
        f"<customer_email>\nSubject: {email['subject']}\n\n{email['email']}\n</customer_email>\n\n"
        f"<agent_reply>\n{reply}\n</agent_reply>\n\n"
        f"<checklist>\n{checklist}\n</checklist>\n\n"
        "Grade every checklist item. Return one entry per item, using the item's number as \"index\"."
    )
    return dict(
        model=model,
        max_tokens=jcfg["max_tokens"],
        # The rubric and policy are identical for every request, so they go first and are cached.
        system=[{"type": "text", "text": f"{rubric}\n\n<store_policy>\n{policy}\n</store_policy>", "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        output_config={"effort": jcfg["effort"], "format": {"type": "json_schema", "schema": SCHEMA}},
    )


def load_inputs(family: str):
    cfg = load_config(family)
    rubric = (ROOT / "prompts" / "judge_rubric.md").read_text().strip()
    policy = (ROOT / "data" / "policy.md").read_text().strip()
    emails = {e["id"]: e for e in read_jsonl(ROOT / "data" / "emails.jsonl")}
    gens = read_jsonl(out_dir(family) / "generations.jsonl")
    return cfg, rubric, policy, emails, gens


def estimate(client, jcfg, model, rubric, policy, emails, todo, sample_n=12) -> dict:
    rng = random.Random(0)
    sample = rng.sample(todo, min(sample_n, len(todo)))
    counts = []
    for g in sample:
        p = build_params(jcfg, model, rubric, policy, emails[g["email_id"]], g["text"])
        counts.append(client.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"]).input_tokens)
    mean_in = sum(counts) / len(counts)
    in_price, out_price = jcfg["prices"][model]
    discount = 0.5 if jcfg["use_batch"] else 1.0
    n = len(todo)
    cost = discount * (n * mean_in * in_price + n * jcfg["est_output_tokens_per_call"] * out_price) / 1e6
    return {
        "model": model, "n_calls": n, "mean_input_tokens": round(mean_in), "sampled_calls": len(counts),
        "assumed_output_tokens_per_call": jcfg["est_output_tokens_per_call"],
        "batch_discount": discount, "estimated_cost_usd": round(cost, 2),
        "note": "Estimate, not a bound. Input tokens are counted on a sample; output tokens per call are assumed.",
    }


def parse_result(msg, n_items: int) -> dict:
    if msg.stop_reason == "refusal":
        return {"error": "refusal"}
    if msg.stop_reason == "max_tokens":
        return {"error": "max_tokens"}
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"error": "bad_json"}
    met = {int(i["index"]): bool(i["met"]) for i in data["items"]}
    if set(met) != set(range(n_items)):
        return {"error": f"judge returned items {sorted(met)} but checklist has {n_items}"}
    return {
        "items": [{"index": i, "met": met[i], "evidence": next(x["evidence"] for x in data["items"] if int(x["index"]) == i)} for i in range(n_items)],
        "policy_violation": bool(data["policy_violation"]),
        "score": sum(met.values()) / n_items,
        "usage": {"input": msg.usage.input_tokens, "output": msg.usage.output_tokens,
                  "cache_read": msg.usage.cache_read_input_tokens or 0, "cache_write": msg.usage.cache_creation_input_tokens or 0},
    }


def cmd_estimate_or_run(args, run: bool) -> None:
    cfg, rubric, policy, emails, gens = load_inputs(args.family)
    jcfg = cfg["judge"]
    out_path = out_dir(args.family) / "judge.jsonl"
    existing = read_jsonl(out_path)
    # A verdict counts only if it is error-free and was made on the current reply text.
    current = {row_id(g): text_hash(g["text"]) for g in gens}
    done = {r["row_id"] for r in existing if "error" not in r and r.get("text_hash") == current.get(r["row_id"])}
    todo = [g for g in gens if row_id(g) not in done]
    client = anthropic.Anthropic()
    spent = spent_so_far(jcfg)
    cap = jcfg["max_cost_usd"]

    # One judge model per project: every family and every retry must use the same one,
    # or scores would not be comparable. The first run decides; later runs are pinned.
    # Families listed in judge.comparable_families (the real study) share one judge model.
    # The pipeline-test family is pinned only to itself.
    group = jcfg["comparable_families"] if args.family in jcfg["comparable_families"] else [args.family]
    used = {r["judge_model"] for fam in group for r in read_jsonl(ROOT / "outputs" / fam / "judge.jsonl") if "error" not in r}
    if len(used) > 1:
        sys.exit(f"judge.jsonl files for {group} already mix judge models {sorted(used)}. Fix that before judging more.")
    pinned = next(iter(used), None)
    if args.model and pinned and args.model != pinned:
        sys.exit(f"Existing verdicts were made by {pinned}. Refusing to mix in {args.model}.")
    model = args.model or pinned or jcfg["model"]

    if todo:
        est = estimate(client, jcfg, model, rubric, policy, emails, todo)
        if spent + est["estimated_cost_usd"] > cap and not args.model and not pinned:
            fb = jcfg["fallback_model"]
            est_fb = estimate(client, jcfg, fb, rubric, policy, emails, todo)
            print(f"{model} would cost about ${est['estimated_cost_usd']}, over the ${cap:.2f} cap. {fb} would cost about ${est_fb['estimated_cost_usd']}.")
            if spent + est_fb["estimated_cost_usd"] <= cap:
                model, est = fb, est_fb
                print(f"Using {fb} to stay under the cap. Record this model choice in Project_Log.md.")
        est.update(spent_so_far_usd=round(spent, 2), cap_usd=cap, projected_total_usd=round(spent + est["estimated_cost_usd"], 2))
        print(json.dumps(est, indent=2))
        (results_dir(args.family) / "judge_estimate.json").write_text(json.dumps(est, indent=2))
    else:
        print("Nothing to judge: every generation already has a verdict.")
    if not run:
        return
    if todo and spent + est["estimated_cost_usd"] > cap and not args.yes_over_budget:
        sys.exit(f"Spent ${spent:.2f} so far plus an estimated ${est['estimated_cost_usd']} is over the ${cap:.2f} cap (judge.max_cost_usd). Not running.")
    if todo:
        judge_todo(args, jcfg, client, model, rubric, policy, emails, todo, out_path)
    write_summary(args.family, jcfg, gens, out_path)


def judge_todo(args, jcfg, client, model, rubric, policy, emails, todo, out_path) -> None:
    by_id = {row_id(g): g for g in todo}
    state_path = out_dir(args.family) / "judge_batch.json"
    if jcfg["use_batch"]:
        if state_path.exists() and not args.new_batch:
            batch_id = json.loads(state_path.read_text())["batch_id"]
            print(f"Resuming batch {batch_id}")
        else:
            # custom_id must be short and simple, so use an index and keep the mapping on disk.
            ids = sorted(by_id)
            requests = [
                Request(custom_id=f"r{i}", params=MessageCreateParamsNonStreaming(**build_params(jcfg, model, rubric, policy, emails[by_id[rid]["email_id"]], by_id[rid]["text"])))
                for i, rid in enumerate(ids)
            ]
            batch = client.messages.batches.create(requests=requests)
            batch_id = batch.id
            state_path.write_text(json.dumps({"batch_id": batch_id, "model": model, "ids": ids}, indent=2))
            print(f"Submitted batch {batch_id} with {len(requests)} requests")
        state = json.loads(state_path.read_text())
        while True:
            batch = client.messages.batches.retrieve(batch_id)
            if batch.processing_status == "ended":
                break
            print(f"  status={batch.processing_status} processing={batch.request_counts.processing} succeeded={batch.request_counts.succeeded}")
            time.sleep(60)
        n_ok = n_bad = 0
        for result in client.messages.batches.results(batch_id):
            rid = state["ids"][int(result.custom_id[1:])]
            if rid not in by_id:
                continue
            g = by_id[rid]
            if result.result.type == "succeeded":
                verdict = parse_result(result.result.message, len(emails[g["email_id"]]["checklist"]))
            else:
                verdict = {"error": result.result.type}
            n_ok += "error" not in verdict
            n_bad += "error" in verdict
            append_jsonl(out_path, {"row_id": rid, "model": g["model"], "email_id": g["email_id"], "sample_id": g["sample_id"], "judge_model": state["model"], "batch": True, "text_hash": text_hash(g["text"]), **verdict})
        state_path.rename(state_path.with_suffix(".done.json"))
        print(f"Judged {n_ok} replies, {n_bad} errors. Re-run to retry errors.")
    else:
        for n, (rid, g) in enumerate(sorted(by_id.items()), 1):
            try:
                msg = client.messages.create(**build_params(jcfg, model, rubric, policy, emails[g["email_id"]], g["text"]))
                verdict = parse_result(msg, len(emails[g["email_id"]]["checklist"]))
            except anthropic.RateLimitError:
                time.sleep(30)
                verdict = {"error": "rate_limit"}
            except anthropic.APIStatusError as e:
                verdict = {"error": f"api_{e.status_code}"}
            except anthropic.APIConnectionError:
                verdict = {"error": "connection"}
            append_jsonl(out_path, {"row_id": rid, "model": g["model"], "email_id": g["email_id"], "sample_id": g["sample_id"], "judge_model": model, "batch": False, "text_hash": text_hash(g["text"]), **verdict})
            if n % 25 == 0:
                print(f"  {n}/{len(by_id)}")



def latest_verdicts(gens: list[dict], out_path: Path) -> dict[str, dict]:
    """The newest error-free verdict per reply, made on the current reply text."""
    current = {row_id(g): text_hash(g["text"]) for g in gens}
    latest = {}
    for r in read_jsonl(out_path):
        if "error" not in r and r.get("text_hash") == current.get(r["row_id"]):
            latest[r["row_id"]] = r
    return latest


def write_summary(family: str, jcfg: dict, gens: list[dict], out_path: Path) -> None:
    latest = latest_verdicts(gens, out_path)
    expected: dict[str, int] = {}
    for g in gens:
        expected[g["model"]] = expected.get(g["model"], 0) + 1
    out = {}
    for m, n_expected in expected.items():
        rows = [r for r in latest.values() if r["model"] == m]
        if not rows:
            continue
        out[m] = {
            "n": len(rows), "n_expected": n_expected, "n_missing": n_expected - len(rows),
            "policy_accuracy": sum(r["score"] for r in rows) / len(rows),
            "policy_violation_rate": sum(r["policy_violation"] for r in rows) / len(rows),
            "judge_model": rows[0]["judge_model"],
        }
    spend = sum(usage_cost(r["usage"], r["judge_model"], jcfg, r.get("batch", True)) for r in read_jsonl(out_path) if "usage" in r)
    (results_dir(family) / "judge.json").write_text(json.dumps(out, indent=2))
    (results_dir(family) / "judge_spend.json").write_text(json.dumps({"family_spend_usd": round(spend, 4), "all_families_spend_usd": round(spent_so_far(jcfg), 4)}, indent=2))
    print(json.dumps(out, indent=2))
    incomplete = {m: v["n_missing"] for m, v in out.items() if v["n_missing"]}
    if incomplete:
        print(f"WARNING: verdicts missing for some replies {incomplete}. Re-run `judge.py run` to retry them. Scores above exclude the missing replies.")
    print(f"Measured judge spend for {family}: ${spend:.2f}")


def cmd_human_sheet(args) -> None:
    """A random 10% of judged replies, one row per checklist item, with no judge verdicts."""
    cfg, _, _, emails, gens = load_inputs(args.family)
    jcfg = cfg["judge"]
    judged = set(latest_verdicts(gens, out_dir(args.family) / "judge.jsonl"))
    pool = sorted(row_id(g) for g in gens if row_id(g) in judged)
    rng = random.Random(jcfg["human_check_seed"])
    picked = set(rng.sample(pool, max(1, round(jcfg["human_check_fraction"] * len(pool)))))
    path = out_dir(args.family) / "human_check.csv"
    if path.exists() and not args.force:
        sys.exit(f"{path} already exists (it may hold your answers). Use --force to overwrite.")
    order = [g for g in gens if row_id(g) in picked]
    rng.shuffle(order)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check_id", "email", "reply", "item_index", "checklist_item", "human_met (1 or 0)"])
        for n, g in enumerate(order):
            e = emails[g["email_id"]]
            for i, item in enumerate(e["checklist"]):
                # check_id hides the model name. The mapping lives in human_check_key.json.
                w.writerow([f"C{n:03d}", f"Subject: {e['subject']}\n\n{e['email']}", g["text"], i, item, ""])
    key = {f"C{n:03d}": row_id(g) for n, g in enumerate(order)}
    (out_dir(args.family) / "human_check_key.json").write_text(json.dumps(key, indent=2))
    print(f"Wrote {path} with {len(order)} replies. Fill the last column with 1 or 0, using data/policy.md and prompts/judge_rubric.md.")


def cmd_agreement(args) -> None:
    key = json.loads((out_dir(args.family) / "human_check_key.json").read_text())
    _, _, _, _, gens = load_inputs(args.family)
    judge = latest_verdicts(gens, out_dir(args.family) / "judge.jsonl")
    pairs = []
    with open(out_dir(args.family) / "human_check.csv", newline="") as f:
        for row in csv.DictReader(f):
            h = row["human_met (1 or 0)"].strip()
            if h not in ("0", "1"):
                continue
            j = judge[key[row["check_id"]]]["items"][int(row["item_index"])]["met"]
            pairs.append((h == "1", j))
    if not pairs:
        sys.exit("No human answers found in human_check.csv yet.")
    n = len(pairs)
    agree = sum(h == j for h, j in pairs) / n
    ph, pj = sum(h for h, _ in pairs) / n, sum(j for _, j in pairs) / n
    pe = ph * pj + (1 - ph) * (1 - pj)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")
    out = {"n_items": n, "agreement_rate": agree, "cohens_kappa": kappa, "human_met_rate": ph, "judge_met_rate": pj}
    (results_dir(args.family) / "judge_agreement.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("command", choices=["estimate", "run", "human-sheet", "agreement"])
    ap.add_argument("--model", help="override the judge model (skips the automatic fallback)")
    ap.add_argument("--yes-over-budget", action="store_true")
    ap.add_argument("--new-batch", action="store_true", help="ignore a saved in-flight batch id")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.command == "estimate":
        cmd_estimate_or_run(args, run=False)
    elif args.command == "run":
        cmd_estimate_or_run(args, run=True)
    elif args.command == "human-sheet":
        cmd_human_sheet(args)
    else:
        cmd_agreement(args)


if __name__ == "__main__":
    main()
