#!/bin/bash
set -u
out="$1"
mkdir -p "$out"
git ls-files '*.py' | LC_ALL=C sort > "$out/files"
grep -v '^archive/' "$out/files" > "$out/active"
grep '^archive/' "$out/files" > "$out/archive"
for scope in active archive; do
  list=()
  while IFS= read -r line; do list+=("$line"); done < "$out/$scope"
  .venv/bin/ruff check --output-format=json "${list[@]}" > "$out/$scope.ruff.json" 2>"$out/$scope.ruff.err"
  echo "$scope ruff $?"
  .venv/bin/pyrefly check -j 2 --output-format=json "${list[@]}" > "$out/$scope.pyrefly.json" 2>"$out/$scope.pyrefly.err"
  echo "$scope pyrefly $?"
done
