#!/bin/bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)";repo="$(realpath "$1")";native="$(realpath "$2")";prior="$(realpath "$3")";out="$(realpath -m "$4")";test ! -e "$out";mkdir "$out"
(cd "$repo" && sha256sum -c "$src/repo-inputs.sha256");(cd "$prior" && sha256sum -c "$src/prior-inputs.sha256")
cp "$src"/{protocol.md,observations.json,registration.json,preflight.py,preflight.json,preflight-retained.py,preflight-retained.json,build.py,prereg.sha256,freeze.sha256,renderer.py,evaluate.py,viewer.ts,prepare_viewer.py,capture.mjs,capture.sh,make-board.py} "$out/"
(cd "$out" && sha256sum -c prereg.sha256)
py="${PYTHON:-python3}";export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 10 "$py" "$out/build.py" "$repo" "$native" "$out"
(cd "$out" && grep -v ' build.json$' freeze.sha256 |sha256sum -c -)
mv "$out/build.json" "$out/build-replay.json";cp "$src/build.json" "$out/build.json"
nice -n 10 "$py" "$out/evaluate.py" "$repo" "$native" "$out" "$prior"
"$py" - "$src" "$out" <<'PY'
import sys,json
from pathlib import Path
a,b=map(Path,sys.argv[1:]);x=json.loads((a/'result.json').read_text());y=json.loads((b/'result.json').read_text());x.pop('seconds');y.pop('seconds');assert x==y
PY
if [ "${5:-}" = "--stock" ]; then
 node --input-type=module - "$out" "$repo" <<'JS'
import {createRequire} from 'node:module';const [d,repo]=process.argv.slice(2);const req=createRequire(repo+'/package.json');const {build}=req('esbuild');const fs=req('fs');await build({stdin:{contents:fs.readFileSync(d+'/viewer.ts','utf8'),resolveDir:repo,sourcefile:'viewer.ts',loader:'ts'},bundle:true,format:'iife',platform:'browser',target:'es2022',outfile:d+'/viewer.js'});
JS
 "$py" "$out/prepare_viewer.py" "$repo" "$native" "$out" "$out/viewer.js" "$out/viewer.html"
 "$out/capture.sh" "$native"
 "$py" "$out/make-board.py" "$out" "$prior"
fi
