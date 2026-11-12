"""Build the blind human rating page.

Writes two things, in two different folders:
  outputs/<family>/rating/index.html     the page raters open. Contains replies and labels A, B, C... only.
  outputs/<family>/rating_key/key.json   the answer key (label -> model). Never loaded by the page.

Send raters ONLY the rating/ folder. They rank the replies for each email on
how human and warm they sound (1 = most human and warm), may comment, and
export a CSV. Put returned CSVs in outputs/<family>/ratings/.

Emails are split into forms of 20 (5 per topic) so one sitting is manageable.

Usage:
  uv run python scripts/make_rating.py --family gemma
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load_config, out_dir, read_jsonl  # noqa: E402

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Support reply rating</title>
<style>
  :root { color-scheme: light dark; --line: #8884; --accent: #2b6cb0; }
  body { font: 16px/1.5 system-ui, sans-serif; max-width: 860px; margin: 0 auto; padding: 24px 16px 96px; }
  h1 { font-size: 1.4rem; } h2 { font-size: 1.1rem; margin-top: 2.2rem; }
  .box { border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; margin: 10px 0; }
  .email { background: #8881; white-space: pre-wrap; }
  .reply { white-space: pre-wrap; }
  .reply-head { display: flex; justify-content: space-between; align-items: center; font-weight: 600; margin-bottom: 6px; }
  select, input, textarea, button { font: inherit; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--line); }
  textarea { width: 100%; box-sizing: border-box; min-height: 56px; }
  button { background: var(--accent); color: #fff; border: 0; padding: 10px 16px; cursor: pointer; }
  .bar { position: fixed; left: 0; right: 0; bottom: 0; background: Canvas; border-top: 1px solid var(--line); padding: 10px 16px; display: flex; gap: 12px; align-items: center; justify-content: center; }
  .warn { color: #c53030; font-weight: 600; } .ok { color: #2f855a; font-weight: 600; }
  .setup label { display: inline-block; margin-right: 16px; }
</style>
</head>
<body>
<h1>How human and warm does each reply sound?</h1>
<p>Each section shows one customer email and several replies, labeled A, B, C and so on. Rank the replies from <b>1 (sounds most like a warm, real person)</b> to <b>__N__ (sounds least like one)</b>. Use each rank once per email. Judge the voice only, not whether the facts are right. Comments are optional. Your progress is saved in this browser.</p>
<div class="box setup">
  <label>Your name or initials <input id="rater" size="14"></label>
  <label>Form <select id="form"></select></label>
</div>
<div id="items"></div>
<div class="bar"><span id="status"></span><button id="export">Export CSV</button></div>
<script>
const DATA = __DATA__;
const KEY = "rating-" + DATA.study + "-" + DATA.build;
let state = JSON.parse(localStorage.getItem(KEY) || '{"rater":"","form":0,"ranks":{},"comments":{}}');
const $ = s => document.querySelector(s);
const save = () => localStorage.setItem(KEY, JSON.stringify(state));
const formSel = $("#form");
DATA.forms.forEach((f, i) => formSel.add(new Option("Form " + (i + 1) + " (" + f.length + " emails)", i)));
formSel.value = state.form; $("#rater").value = state.rater;
$("#rater").oninput = e => { state.rater = e.target.value.trim(); save(); };
formSel.onchange = e => { state.form = +e.target.value; save(); render(); };

function emailDone(id) {
  const item = DATA.items[id], r = state.ranks[id] || {};
  const vals = item.replies.map(x => r[x.label]).filter(Boolean);
  return vals.length === item.replies.length && new Set(vals).size === vals.length;
}
function refreshStatus() {
  const ids = DATA.forms[state.form], done = ids.filter(emailDone).length;
  $("#status").textContent = done + " of " + ids.length + " emails ranked";
  $("#status").className = done === ids.length ? "ok" : "";
  ids.forEach(id => { const el = document.getElementById("msg-" + id); if (!el) return;
    const r = state.ranks[id] || {}, vals = Object.values(r).filter(Boolean);
    el.textContent = new Set(vals).size !== vals.length ? "Each rank can be used once." : ""; });
}
function render() {
  const root = $("#items"); root.innerHTML = "";
  DATA.forms[state.form].forEach((id, n) => {
    const item = DATA.items[id], sec = document.createElement("section");
    sec.innerHTML = "<h2>Email " + (n + 1) + " of " + DATA.forms[state.form].length + "</h2>";
    const em = document.createElement("div"); em.className = "box email"; em.textContent = item.email; sec.append(em);
    item.replies.forEach(rep => {
      const box = document.createElement("div"); box.className = "box";
      const head = document.createElement("div"); head.className = "reply-head";
      const sel = document.createElement("select"); sel.add(new Option("rank", ""));
      for (let k = 1; k <= item.replies.length; k++) sel.add(new Option(k, k));
      sel.value = (state.ranks[id] || {})[rep.label] || "";
      sel.onchange = () => { (state.ranks[id] = state.ranks[id] || {})[rep.label] = +sel.value || null; save(); refreshStatus(); };
      const name = document.createElement("span"); name.textContent = "Reply " + rep.label;
      head.append(name, sel);
      const body = document.createElement("div"); body.className = "reply"; body.textContent = rep.text;
      box.append(head, body); sec.append(box);
    });
    const msg = document.createElement("div"); msg.className = "warn"; msg.id = "msg-" + id; sec.append(msg);
    const ta = document.createElement("textarea"); ta.placeholder = "Optional comment on this email's replies";
    ta.value = state.comments[id] || ""; ta.oninput = () => { state.comments[id] = ta.value; save(); };
    sec.append(ta); root.append(sec);
  });
  refreshStatus();
}
const q = v => '"' + String(v == null ? "" : v).replace(/"/g, '""') + '"';
$("#export").onclick = () => {
  if (!state.rater) { alert("Please enter your name or initials first."); return; }
  const ids = DATA.forms[state.form], missing = ids.filter(id => !emailDone(id)).length;
  if (missing && !confirm(missing + " emails are not fully ranked. Export anyway?")) return;
  const rows = [["rater", "study", "build", "form", "email_id", "label", "rank", "comment"]];
  ids.forEach(id => DATA.items[id].replies.forEach(rep =>
    rows.push([state.rater, DATA.study, DATA.build, state.form + 1, id, rep.label, (state.ranks[id] || {})[rep.label] || "", state.comments[id] || ""])));
  const blob = new Blob([rows.map(r => r.map(q).join(",")).join("\n")], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "ratings_" + DATA.study + "_form" + (state.form + 1) + "_" + state.rater.replace(/\W+/g, "_") + ".csv"; a.click();
};
render();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    args = ap.parse_args()
    cfg = load_config(args.family)
    rcfg = cfg["rating"]
    fam = cfg["family"]
    wanted = [f"{fam}-{k}" for k in cfg["rating_models"]]
    emails = read_jsonl(ROOT / "data" / "emails.jsonl")
    gens = {(g["model"], g["email_id"]): g["text"] for g in read_jsonl(out_dir(fam) / "generations.jsonl") if g["sample_id"] == rcfg["sample_id"]}
    missing = [(m, e["id"]) for m in wanted for e in emails if (m, e["id"]) not in gens]
    if missing:
        sys.exit(f"{len(missing)} replies are missing from generations.jsonl, e.g. {missing[:3]}. Run generate.py first.")

    rng = random.Random(rcfg["seed"])
    labels = string.ascii_uppercase[: len(wanted)]
    items, key = {}, {}
    for e in emails:
        order = wanted[:]
        rng.shuffle(order)
        key[e["id"]] = dict(zip(labels, order))
        items[e["id"]] = {
            "email": f"Subject: {e['subject']}\n\n{e['email']}",
            "replies": [{"label": lab, "text": gens[(m, e["id"])]} for lab, m in zip(labels, order)],
        }
    # Forms: deal each topic's emails round-robin so every form has the same topic mix.
    n_forms = max(1, len(emails) // rcfg["emails_per_form"])
    forms = [[] for _ in range(n_forms)]
    by_topic: dict[str, list[str]] = {}
    for e in emails:
        by_topic.setdefault(e["topic"], []).append(e["id"])
    for ids in by_topic.values():
        rng.shuffle(ids)
        for i, eid in enumerate(ids):
            forms[i % n_forms].append(eid)
    for f in forms:
        rng.shuffle(f)

    # The page must not reveal which model family is being rated, so it carries a
    # neutral study code. The build id is a hash of the key and the reply texts, so
    # CSVs from an older page can never be joined against a newer key.
    digest = hashlib.sha1(json.dumps({"key": key, "items": items, "forms": forms}, sort_keys=True).encode()).hexdigest()
    study = "study-" + hashlib.sha1(f"{fam}-{rcfg['seed']}".encode()).hexdigest()[:6]
    build = digest[:10]
    meta = {"study": study, "build": build, "forms": forms}
    data = {**meta, "items": items}
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace("__DATA__", payload).replace("__N__", str(len(wanted)))
    # Hard guarantee: no model or family name in the page outside the reply texts themselves.
    shell = (PAGE + json.dumps(meta)).lower()
    for secret in [fam, cfg["base"], cfg["instruct"], *wanted, *(cfg.get("stages") or {}).values()]:
        assert secret.lower() not in shell, f"model identity '{secret}' leaked into the rating page"
    leaks = [eid for eid, it in items.items() for r in it["replies"] if fam.lower() in r["text"].lower()]
    if leaks:
        print(f"WARNING: {len(leaks)} reply texts mention the word '{fam}' (emails {sorted(set(leaks))[:5]}). Check them before sending the page out.")

    rating_dir = out_dir(fam) / "rating"
    key_dir = out_dir(fam) / "rating_key"
    rating_dir.mkdir(exist_ok=True)
    key_dir.mkdir(exist_ok=True)
    (out_dir(fam) / "ratings").mkdir(exist_ok=True)
    (rating_dir / "index.html").write_text(page)
    (key_dir / "key.json").write_text(json.dumps({"family": fam, "study": study, "build": build, "models": wanted, "forms": forms, "key": key}, indent=2))
    print(f"Page: {rating_dir / 'index.html'}  ({len(emails)} emails, {len(wanted)} replies each, {n_forms} forms)")
    print(f"Key:  {key_dir / 'key.json'}  (do not send this to raters)")


if __name__ == "__main__":
    main()
