#!/usr/bin/env bash
# Daily audit of all entries, including external backfills (status pending_audit). Identical in both catalog repos.
# Meant for a script-only cron job after both daily scans:  bash tools/daily_audit.sh
# Steps: git precheck (same rules as the daily scan) -> catalog_tool.py cross-sync (reverse links for the other
# catalog's cross relations) -> pattern-sync (derive catalog/patterns + entry `pattern` from the var forest)
# -> tools/catalog_audit.py run -> build views -> validate -> stage only catalog/ + views/
# -> commit "daily audit YYYY-MM-DD: <repo>" -> push -> verify remote.
# Exits 0 without committing when nothing is pending and neither sync changed anything. Needs JUDGE_API_KEY.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
REPO=$(basename "$PWD" | sed 's/_error_review$//')
DAY=$(date -u +%F)
say() { echo "$(date -u +%FT%TZ) $*"; }

# 1. Serialize writers, including the whole audit and push, not just fetch.
lock=$(git rev-parse --git-path fault-catalog.lock) || exit 1
exec 9>>"$lock" || exit 1
flock -n 9 || { say "BLOCKED: catalog lock busy"; exit 1; }
bash tools/fault_sync_main.sh || { say "BLOCKED: Git preflight failed"; exit 1; }

scratch=${TMPDIR:-${HERMES_HOME:-/root/.hermes/profiles/third}/cache/scratch}
mkdir -p "$scratch" || exit 1
tmp=$(mktemp -d "$scratch/audit-$REPO.XXXXXXXX") || exit 1
trap 'rm -f "$tmp"/{cross,pattern,validate}.json; rmdir "$tmp"' EXIT
# 2. reverse links for cross relations the other catalog made (deterministic, no gateway calls)
/usr/bin/python3 tools/catalog_tool.py cross-sync > "$tmp/cross.json" || { say "FAILED: cross-sync"; exit 1; }
CROSS=$(/usr/bin/python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['added']))" "$tmp/cross.json")
[ "$CROSS" = 0 ] || say "cross-sync: added $CROSS reverse cross link(s)"

# 2b. pattern layer: membership is derived from var relations, so a relation the scan wrote last night
# puts its entry in the right family here (deterministic, no gateway calls, idempotent).
/usr/bin/python3 tools/catalog_tool.py pattern-sync > "$tmp/pattern.json" || { say "FAILED: pattern-sync"; exit 1; }
PATS=$(/usr/bin/python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d['created']) + len(d['membership_changed']) + d['entries_touched'])" "$tmp/pattern.json")
[ "$PATS" = 0 ] || say "pattern-sync: $PATS pattern/entry change(s)"

PENDING=$(/usr/bin/python3 tools/catalog_tool.py stats | /usr/bin/python3 -c "import json,sys; print(json.load(sys.stdin)['status'].get('pending_audit', 0))")
if [ "$PENDING" = 0 ] && [ "$CROSS" = 0 ] && [ "$PATS" = 0 ]; then say "nothing pending; no commit"; exit 0; fi

# 3-5. audit, rebuild views, validate
if [ "$PENDING" != 0 ]; then
  say "auditing $PENDING pending entries"
  /usr/bin/python3 tools/catalog_audit.py run || { say "FAILED: audit run"; exit 1; }
fi
/usr/bin/python3 tools/catalog_tool.py build > /dev/null || { say "FAILED: build"; exit 1; }
/usr/bin/python3 tools/catalog_tool.py validate > "$tmp/validate.json" || {
  say "FAILED: validate"; head -c 2000 "$tmp/validate.json"; exit 1; }

# 6. commit only the catalog deliverables, push, verify
git add catalog/entries catalog/audit catalog/patterns views || { say "FAILED: staging"; exit 1; }
git diff --cached --quiet && { say "no changes after audit; no commit"; exit 0; }
git -c core.whitespace=-blank-at-eol diff --cached --check -- . ':!*.csv' ':!*.jsonl' || { say "FAILED: whitespace check"; exit 1; }
git commit -q -m "daily audit $DAY: $REPO" || { say "FAILED: commit"; exit 1; }
git push -q origin HEAD:main || { say "FAILED: push (local commit $(git rev-parse --short HEAD) not synced)"; exit 1; }
REMOTE=$(git ls-remote origin refs/heads/main | cut -f1)
[ "$REMOTE" = "$(git rev-parse HEAD)" ] && say "OK: pushed $(git rev-parse --short HEAD)" || { say "FAILED: remote $REMOTE != local"; exit 1; }
