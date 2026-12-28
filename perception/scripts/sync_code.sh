#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
test "$(git remote get-url origin)" = "https://github.com/egod1537/suika-ai"
test "$(git branch --show-current)" = "feature/perception-source"
test -z "$(git status --porcelain)"
git fetch origin refs/heads/feature/perception-source
git merge --ff-only FETCH_HEAD
