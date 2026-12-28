#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
R="$(realpath "$1")"; A="$(realpath ../animake-willow-rebuild62)"
PY="${PYTHON:-$R/.venv/bin/python}"
test "$(sha256sum "$A/output/willow-rebuilt.glb"|cut -d' ' -f1)" = 633d6b50db42d0642c54d3b925ca1d341a1e6b4d6abea1cecd485e031526b35f
test "$(sha256sum "$A/output/head/head-ears.glb"|cut -d' ' -f1)" = 966e45498e87b886035072fa07057e53e55cf662431b7c304fc73669dfb2ec4c
# Run in a fresh scratch copy, not the immutable evidence folder.
mkdir -p output
test ! -e output/willow-rebuilt.glb
test ! -e output/head || test -L output/head
test -e output/head || ln -s "$A/output/head" output/head
test -e output/new-skull-section-support.json || ln -s "$A/output/new-skull-section-support.json" output/new-skull-section-support.json
test -e base || ln -s "$A/base" base
test -e node_modules || ln -s "$A/node_modules" node_modules
sha256sum -c prereg.sha256
node code/body-hair.mjs
"$PY" code/assemble.py
test "$(sha256sum output/willow-rebuilt.glb|cut -d' ' -f1)" = 9fecd9c7c5fb733c726370de39d6d2bf9f48c9fae9d824a5dae25f55b04bb4e8
"$PY" code/evaluate-budget.py "$R"
"$PY" code/capture-budget.py
"$PY" code/compare-budget.py --repo "$R" --baseline "$A"
