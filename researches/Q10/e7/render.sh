#!/bin/bash
set -euo pipefail
: "${ANIMAKE_CHROMIUM_TMP_ROOT:?Set the authorized headless Chromium temp directory}"
D=$(cd "$(dirname "$0")"&&pwd);arm=$1;sha=$(sha256sum "$D/$arm-actual.glb"|cut -d' ' -f1);out="$D/$arm-consumer.png";port=19743
profile=$(mktemp -d "${ANIMAKE_CHROMIUM_TMP_ROOT}/hair-pigment62-XXXXXX")
python3 -m http.server "$port" --bind 127.0.0.1 --directory "$D" >"$out.server.log" 2>&1 & srv=$!
trap 'kill "$srv" 2>/dev/null || true; if [[ -n "${pid:-}" ]]; then kill "$pid" 2>/dev/null || true; fi; rm -rf "$profile"' EXIT
sleep 1
url="http://127.0.0.1:$port/view.html?arm=$arm"
chromium --headless --no-sandbox --disable-dev-shm-usage --use-angle=swiftshader --enable-unsafe-swiftshader --no-first-run --no-default-browser-check --disable-background-networking --remote-debugging-port=0 --user-data-dir="$profile" "$url" >"$out.browser.log" 2>&1 & pid=$!
node "$D/capture.mjs" "$profile" "$url" "$out" "$sha" >"$out.capture.log"
