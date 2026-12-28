#!/usr/bin/env bash
# replay-modern.sh /path/R194.glb /path/blender-skills /path/node_modules /absolute/blender5.2.6 /empty/out
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
native="$(realpath "$1")"; upstream="$(realpath "$2")"; node_modules="$(realpath "$3")"; blender="$(realpath "$4")"; mkdir -p "$5"; out="$(realpath "$5")"
[[ -z "$(ls -A "$out")" ]] || { echo 'Output must initially be empty'; exit 3; }
[[ "$(git -C "$upstream" rev-parse HEAD)" == d26a1324ab74b5e1b952b1f7d5e776231d3aae8e ]]
[[ "$(sha256sum "$blender" | cut -d' ' -f1)" == c5907a884f93fb077567b5fc68e6cc62d9fdc5f9e44641331c033ec17e986f17 ]]
scripts="$upstream/skills/blender-export-pipelines/scripts"
python -B "$here/make_native.py" --source "$native" --out "$out/A-native.glb" > "$out/native-control-receipt.json"
cd "$out"
OMP_NUM_THREADS=2 "$blender" -b --factory-startup --python-exit-code 19 -P "$here/modern-5.2.6/blender_modern.py" -- "$out/A-native.glb" "$out" "$scripts" > modern-export.log 2>&1
test -s B-modern.glb
# Same fixed sampler in both versions accesses this local alias only.
ln -s B-modern.glb B-compat.glb
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B "$here/verify_native.py" --native A-native.glb --exported B-modern.glb --output native-fidelity.json
python -B "$here/resource_audit.py" --native A-native.glb --exported B-modern.glb --fidelity native-fidelity.json --output resource-fidelity.json
"$blender" -b --factory-startup --python-exit-code 19 -P "$here/modern-5.2.6/check_modern.py" -- "$out" "$scripts" > modern-check.log 2>&1
NODE_PATH="$node_modules" "$node_modules/.bin/esbuild" "$here/mixer_readback.mjs" --bundle --platform=node --format=esm --outfile=mixer_readback.bundle.mjs
node mixer_readback.bundle.mjs
python -B "$here/compare_mixer.py" --native A-native.glb --exported B-compat.glb --mixer actual-mixer-readback.json --output mixer-independent-comparison.json
g++ -O3 -shared -fPIC "$here/cpu_raster.cc" -o cpu_raster.so
python -B "$here/render_cpu.py" --native A-native.glb --exported B-modern.glb --renderer ./cpu_raster.so --out .
