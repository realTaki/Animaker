#!/usr/bin/env bash
set -euo pipefail
# Run in a new scratch workdir, containing this study's code/source/camera roster and
# the exact base/ tree at a0aff4f53d1b05ee58c7e3fa4db0fa3222424fd5.
cd "$(dirname "$0")/.."
R="$(realpath "$1")"
PY="${PYTHON:-$R/.venv/bin/python}"
mkdir -p output/head
"$PY" code/prepare.py --repo "$R"
# Current generic helper performs the actual fit and writes head/report. A preview failure
# after writing a clean result is recorded separately, as in the original run.
"$PY" base/fit/film_head.py check source/notes.json output/head > output/head-check.log 2>&1
"$PY" base/fit/film_head.py build source/notes.json output/head > output/head-build.log 2>&1 || test -s output/head/head.glb
"$PY" -c 'import json; r=json.load(open("output/head/report.json")); assert r["surface status"]=="CLEAN"'
"$PY" base/fit/ears_from_pictures.py source/ear-marks.json output/head/head.glb --check output/head/ears-check.png --output output/head/head-ears.glb > output/ears-build.log 2>&1 || test -s output/head/head-ears.glb
"$PY" code/skull-support.py
node code/body-hair.mjs
"$PY" code/assemble.py
"$PY" code/qa.py
"$PY" code/capture.py --repo "$R"
"$PY" code/board.py --repo "$R"
