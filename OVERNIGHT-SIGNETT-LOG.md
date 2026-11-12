# Overnight log: Signett, night of 2026-11-11

## Scope decision

Core is the Gemma 3 1B full pipeline. Stretch is the OLMo cloud script with a quote (not run) and the Llama download if access and speed allow. See OVERNIGHT-PLAN.md.

## Ops setup

- `caffeinate -dimsu` running as a background task of the Claude session. Mac on AC power. Lid must stay open and the Claude app must stay open.
- Codex CLI: logged in (checked 23:40).
- Hugging Face: logged in. Gemma access granted. Llama access was still pending at bedtime.
- Anthropic API: no key and no `ant` profile at bedtime. Vj may run `ant auth login` before sleeping. Check `ant auth status` before the judge step.
- Network: measured about 0.2 MB/s at 23:35 while a stalled download was holding the line, then 1.4 MB/s after killing it. The first Gemma download stalled at 67 MB using the xet backend. Retrying with HF_HUB_DISABLE_XET=1 in a retry loop.
- Safety net: one-shot scheduled task `signett-overnight-resume`, due about 05:45.

## Waves

| Wave | Scope | Status | Commit |
|---|---|---|---|
| W0 | Pre-flight | done | (this commit) |
| W1 | Merge and generation on Gemma | in progress: scripts written, blocked on Gemma download | |
| W2 | Automatic evaluation scripts | not started | |
| W3 | Human rating tooling | not started | |
| W4 | Full Gemma run and results | not started | |
| W5 | Cloud script for OLMo (stretch) | not started | |
| W6 | Llama download (stretch) | not started | |

## Status updates

- 23:50 W0: scaffold, data and repo were finished earlier this evening (commits a2357ed, 8e69684). merge.py and generate.py are written but untested because the Gemma weights are not down yet.

## Resume protocol (for a fresh session)

1. Read OVERNIGHT-PLAN.md, this log, CLAUDE.md and Project_Log.md, in that order.
2. Trust commits over claims: run `git log --oneline` and `git status`. A wave is done only if its commit exists.
3. If there is uncommitted work, finish it if it is close and passes the gates, otherwise roll it back with `git stash` (do not delete it).
4. Check that no other session is already working: look for running `scripts/` python processes (`ps aux | grep scripts/`) and for a log status update newer than 45 minutes. If either is true, another session is active. Add a one-line note here and stop.
5. Continue from the first wave that is not done. Gates in OVERNIGHT-PLAN.md are not negotiable.
6. Follow the spending and approval rules in OVERNIGHT-PLAN.md exactly. No rented GPU, no OLMo download, judge only under its rule.
7. Before starting a wave, append a "starting wave" line here. After each wave, update the table and add a status line, then commit and push.
8. In the morning, write a final summary section here and update the status section of CLAUDE.md.
