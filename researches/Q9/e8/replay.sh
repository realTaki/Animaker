#!/usr/bin/env bash
# replay.sh /path/R194.glb /path/official/blender_mcp /path/blender5.2.6 /empty/output /path/shared/Q9/e5/cpu_raster.cc
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source="$(realpath "$1")"; upstream="$(realpath "$2")"; blender="$(realpath "$3")"; mkdir -p "$4"; out="$(realpath "$4")"; raster="$(realpath "$5")"
[[ -z "$(ls -A "$out")" ]]
[[ "$(git -C "$upstream" rev-parse HEAD)" == dbbf836ad4b1025f14a2b3b504c43903f39e0b04 ]]
[[ "$(sha256sum "$source"|cut -d' ' -f1)" == e43f7d2e9a521cab0f27e3834fe471696aeed376fa0d69545d2392a5c9d72775 ]]
[[ "$(sha256sum "$blender"|cut -d' ' -f1)" == c5907a884f93fb077567b5fc68e6cc62d9fdc5f9e44641331c033ec17e986f17 ]]
[[ "$(sha256sum "$raster"|cut -d' ' -f1)" == c1055f23e252fe116e87c22a4a105b12fef0ed5f9b13c91afddbb10b797238e2 ]]
cp "$here"/{protocol.md,protocol-terminate.md,edit_ops.py,prepare_baseline.py,snapshot.py,run_snapshot.py,cli_edit.py,benchmark.py,benchmark_terminate.py,evaluate.py,evaluate_terminate.py,render_board.py} "$out/"
cd "$out"
mkdir home runtime extension
python -m pip install --disable-pip-version-check --no-deps --target "$out/runtime" docutils==0.23.2
env HOME="$out/home" "$blender" --command extension build --source-dir="$upstream/addon/blender_mcp_addon" --output-dir="$out/extension"
z="$(find "$out/extension" -maxdepth 1 -type f -name 'mcp-*.zip' -print -quit)"; test -n "$z"
env HOME="$out/home" "$blender" --online-mode --background --factory-startup --command extension install-file "$z" --repo user_default --enable
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
env HOME="$out/home" "$blender" --background --factory-startup --python-exit-code 19 -P prepare_baseline.py -- "$source" "$out"
mkdir baseline-capture
env HOME="$out/home" "$blender" --background "$out/baseline.blend" --python-exit-code 19 -P run_snapshot.py -- "$out" "$out/baseline-snapshot.json" "$out/baseline-capture"
python -B benchmark.py --root "$out" --blender "$blender" --upstream "$upstream" --out "$out/actual-trials"
python -B evaluate.py --root "$out" --blender "$blender" --trials "$out/actual-trials" --out "$out/evaluation"
python -B benchmark_terminate.py --root "$out" --blender "$blender" --upstream "$upstream" --out "$out/terminate-trials"
# Replay compares against *its own* new primary timing receipt. This is the
# only receipt binding adaptation; exact original driver is archived intact.
python -B - <<'PY'
from pathlib import Path
import hashlib
p=Path('evaluate_terminate.py');s=p.read_text();old='c70d1bd7874f82ed4d557fe8b3b94ad3179c33e7d108d614d50fd79928068c5c';new=hashlib.sha256(Path('evaluation/result.json').read_bytes()).hexdigest();assert s.count(old)==1;Path('evaluate_terminate_replay.py').write_text(s.replace(old,new))
PY
python -B evaluate_terminate_replay.py --root "$out" --blender "$blender"
g++ -O3 -shared -fPIC "$raster" -o cpu_raster.so
python -B render_board.py --root "$out" --raster "$out/cpu_raster.so" --out "$out/evaluation"
# The stored timing figure includes the original measured 73.6% caption.
# Fresh replay produces its own timing and final scientific receipts.
