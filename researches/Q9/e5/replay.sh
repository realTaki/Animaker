#!/usr/bin/env bash
# Real original asset and pinned upstream source must already be present.
# Usage replay.sh /path/original-r194.glb /path/blender-skills /path/node_modules /empty/path/out
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
native="$(realpath "$1")"; upstream="$(realpath "$2")"; node_modules="$(realpath "$3")"; mkdir -p "$4"; out="$(realpath "$4")"
[[ -z "$(ls -A "$out")" ]] || { echo 'Output must initially be empty'; exit 3; }
[[ "$(git -C "$upstream" rev-parse HEAD)" == d26a1324ab74b5e1b952b1f7d5e776231d3aae8e ]]
scripts="$upstream/skills/blender-export-pipelines/scripts"
python -B "$here/make_native.py" --source "$native" --out "$out/A-native.glb" > "$out/native-control-receipt.json"
cd "$out"
# Hash process selection is pre-import infrastructure only, never geometry selection.
for k in {1..8}; do
 set +e
 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 blender -b --factory-startup --python-exit-code 19 -P "$here/replay-preflight.py" -- "$here/blender_roundtrip.py" "$out/A-native.glb" "$out" "$scripts" > "export-attempt-$k.log" 2>&1
 rc=$?
 set -e
 grep -q PREIMPORT_INCOMPATIBLE_HASH_ORDER "export-attempt-$k.log" && continue
 [[ "$rc" -eq 0 ]] || exit "$rc"
 break
done
test -s B-compat.glb
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B "$here/verify_native.py" --native A-native.glb --exported B-compat.glb --output native-fidelity.json
python -B "$here/resource_audit.py" --native A-native.glb --exported B-compat.glb --fidelity native-fidelity.json --output resource-fidelity.json
for k in {1..8}; do
 set +e
 PYTHONHASHSEED=0 blender -b --factory-startup --python-exit-code 19 -P "$here/blender_check.py" -- "$out" "$scripts" > "check-attempt-$k.log" 2>&1
 rc=$?
 set -e
 grep -q PREIMPORT_INCOMPATIBLE_HASH_ORDER "check-attempt-$k.log" && continue
 [[ "$rc" -eq 0 ]] || exit "$rc"
 break
done
test -s blender-reimport-receipt.json
NODE_PATH="$node_modules" "$node_modules/.bin/esbuild" "$here/mixer_readback.mjs" --bundle --platform=node --format=esm --outfile=mixer_readback.bundle.mjs
node mixer_readback.bundle.mjs
python -B "$here/compare_mixer.py" --native A-native.glb --exported B-compat.glb --mixer actual-mixer-readback.json --output mixer-independent-comparison.json
g++ -O3 -shared -fPIC "$here/cpu_raster.cc" -o cpu_raster.so
python -B "$here/render_cpu.py" --native A-native.glb --exported B-compat.glb --renderer ./cpu_raster.so --out .
# Stored result.json describes the original run and is intentionally not rewritten.
# A new replay produces the full new scientific receipts, plus two actual boards.
