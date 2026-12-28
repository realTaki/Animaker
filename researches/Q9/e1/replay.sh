#!/usr/bin/env bash
# Actual frozen experiment; no network access except explicit npm dependency commands by the caller.
set -euo pipefail
cd "$(dirname "$0")"
: "${ANIMAKER_REPO_ROOT:?Point ANIMAKER_REPO_ROOT at an isolated checkout of f3241a64be7dca9bb7a55d24f552c78a1258247c, with its original npm dependencies installed}"
export ANIMAKER_REPO_ROOT="$(realpath "$ANIMAKER_REPO_ROOT")"
PYTHON="${PYTHON:-python3}"
test -f "$ANIMAKER_REPO_ROOT/base/qa/strict_crossing_gate.py"
test -f "$ANIMAKER_REPO_ROOT/scratch/willow/model/hair.ts"
if [[ ! -e node_modules ]]; then ln -s "$ANIMAKER_REPO_ROOT/node_modules" node_modules; fi
test -f node_modules/three/examples/jsm/curves/NURBSSurface.js
test -f loft185/node_modules/three/examples/jsm/geometries/LoftGeometry.js
# Historical snapshot is used so the purely organizational scratch -> tasks move cannot change the source.
"$PYTHON" - "$ANIMAKER_REPO_ROOT" <<'PY'
import hashlib,sys,json
from pathlib import Path
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
lineage=json.loads(Path('portable-source-lineage.json').read_text())['files']
for row in Path('prereg.sha256').read_text().splitlines():
    expected, name=row.split(maxsplit=1)
    if name.startswith('frozen-source/'):
        path=Path(sys.argv[1])/name.removeprefix('frozen-source/')
        assert sha(path)==expected, name
    else:
        item=lineage.get(name)
        if item:
            assert item['original_sha256']==expected, name
            expected=item['portable_sha256']
        assert sha(name)==expected, name
for name,item in lineage.items():
    assert sha(name)==item['portable_sha256'], name
print('Historical source lock and portable root mapping verified')
PY
# Use a fresh copy of this experiment directory for replay. Existing audited results are not overwritten.
if [[ -e out/baseline.json || -e out/comparison.json || -e out/result.json ]]; then
  echo "Replay requires a fresh copy without existing out/{baseline,comparison,result}.json." >&2; exit 1
fi
mkdir -p out
node build.mjs
node harness-bundled.mjs baseline | tee out/baseline-run.log
"$PYTHON" evaluate.py roi | tee out/roi-run.log
date -u '+%FT%TZ' > out/roi-freeze.utc
node harness-bundled.mjs compare | tee out/geometry-run.log
"$PYTHON" evaluate.py compare | tee out/evaluate.log
"$PYTHON" make_board.py
