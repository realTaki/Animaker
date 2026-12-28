#!/bin/bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
role=$1;sha=$(sha256sum "$D/$role-A.glb"|cut -d' ' -f1);out="$D/$role-actual.png";port=${E3_PORT:-18794}
profile=$(mktemp -d "${E3_PROFILE_ROOT:-$HOME/snap/chromium/common}/cloth-e3-XXXXXX")
python3 -m http.server "$port" --bind 127.0.0.1 --directory "$D" >"$out.server.log" 2>&1 &
srv=$!
trap 'kill "$srv" 2>/dev/null || true; if [[ -n "${pid:-}" ]]; then kill "$pid" 2>/dev/null || true; fi; rm -rf "$profile"' EXIT
sleep 1
url="http://127.0.0.1:$port/view.html?role=$role"
"${E3_CHROMIUM:-chromium}" --headless --no-sandbox --disable-dev-shm-usage --use-angle=swiftshader --enable-unsafe-swiftshader --no-first-run --no-default-browser-check --disable-background-networking --remote-debugging-port=0 --user-data-dir="$profile" "$url" >"$out.browser.log" 2>&1 &
pid=$!
node "$D/capture-original.mjs" "$profile" "$url" "$out" "$sha" >"$out.capture.log"
