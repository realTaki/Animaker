#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 5 ];then echo "Usage: capture-replay.sh EXACT_REPO REPLAY_WORK MODEL_GLTF CAMERA_JSON NAME";exit 2;fi
R="$(realpath "$1")"; W="$(realpath "$2")"; MODEL="$(realpath "$3")"; CONFIG="$(realpath "$4")";NAME="$5"
cd "$W"
# Exact original viewer copied by replay; bundle through installed dependency in exact source repo.
node --input-type=module - "$R" "$W" <<'JS'
import {createRequire} from 'node:module';
const [R,W]=process.argv.slice(2),req=createRequire(R+'/package.json');
await req('esbuild').build({entryPoints:[W+'/viewer.mjs'],bundle:true,platform:'browser',format:'iife',outfile:W+'/stage/viewer.js',nodePaths:[R+'/node_modules'],logLevel:'warning'});
JS
# Archived capture script takes explicit path variables; no historical path is required.
export ANIMAKE_PILOT_ROUND2_WORK="$W"
export ANIMAKE_CAPTURE_CDP="$W/capture_local_cdp.mjs"
: "${BROWSER_WORK_DIR:?Set the browser-visible temporary directory}"
bash capture.sh "$MODEL" "$CONFIG" "$NAME"
