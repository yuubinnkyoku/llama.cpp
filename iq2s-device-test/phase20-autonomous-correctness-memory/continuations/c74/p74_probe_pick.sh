#!/usr/bin/env bash
# Phase 74 cherry-pick probe. For each upstream sha: clean tree, attempt the
# pick, and record the real conflict set. Nothing is kept.
# Usage: p74_probe_pick.sh <sha> [<sha> ...]
set -u
BASE=55bf17e13
cd /d/ghq/github.com/yuubinnkyoku/llama.cpp-c74 || exit 1

for sha in "$@"; do
    echo "############ $sha"
    git log -1 --format="%h %s" "$sha"
    git reset --hard "$BASE" >/dev/null 2>&1
    out=$(git cherry-pick -n "$sha" 2>&1)
    rc=$?
    echo "--- cherry-pick exit=$rc"
    echo "$out" | grep -E "CONFLICT|error:" | sed 's/ Version .*//' | head -40
    echo "--- unmerged paths"
    git diff --name-status --diff-filter=U | head -40
    echo "--- conflict marker count per file"
    for f in $(git diff --name-only --diff-filter=U); do
        printf "%-70s %s\n" "$f" "$(grep -c '^<<<<<<<' "$f" 2>/dev/null || echo '-')"
    done
    git reset --hard "$BASE" >/dev/null 2>&1
done
