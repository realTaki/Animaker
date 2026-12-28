#!/bin/bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
mode=$1;sha=$(sha256sum "$D/B-modular-bare.glb"|cut -d' ' -f1);out="$D/actual-$mode.png";port=${E13_PORT:-18791}
profile=$(mktemp -d "${E13_PROFILE_ROOT:-$HOME/snap/chromium/common}/manju-e13-XXXXXX")
python3 -m http.server "$port" --bind 127.0.0.1 --directory "$D" >"$out.server.log" 2>&1 &
srv=$!
trap 'kill "$srv" 2>/dev/null || true; if [[ -n "${pid:-}" ]]; then kill "$pid" 2>/dev/null || true; fi; rm -rf "$profile"' EXIT
sleep 1
url="http://127.0.0.1:$port/view.html?mode=$mode"
"${E13_CHROMIUM:-chromium}" --headless --no-sandbox --disable-dev-shm-usage --use-angle=swiftshader --enable-unsafe-swiftshader --no-first-run --no-default-browser-check --disable-background-networking --remote-debugging-port=0 --user-data-dir="$profile" "$url" >"$out.browser.log" 2>&1 &
pid=$!
node "$D/capture.mjs" "$profile" "$url" "$out" "$sha" >"$out.capture.log"
