#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
page="$1"; out="$2"; receipt="$3"; w="$4"; h="$5"; shaA="$6"; shaC="${7:-}"
# Snap Chromium cannot read arbitrary /workspace from confined default; use a distinct temporary copy accessible to this exact profile.
dir=$(mktemp -d /home/ubuntu/snap/chromium/common/q10e5-semantic-light-XXXXXX)
cleanup(){ if [[ -n "${pid:-}" ]]; then kill "$pid" 2>/dev/null || true; for i in 1 2 3; do kill -0 "$pid" 2>/dev/null || break; sleep 1; done; kill -KILL "$pid" 2>/dev/null || true; fi; rm -rf "$dir"; }
trap cleanup EXIT
cp "$page" "$dir/actual-page.html"
profile="$dir/profile";mkdir "$profile"
url="file://$dir/actual-page.html"
/snap/bin/chromium --headless --no-sandbox --disable-dev-shm-usage --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --remote-debugging-address=127.0.0.1 --remote-debugging-port=0 --user-data-dir="$profile" --window-size="$w,$h" --hide-scrollbars "$url" > "$dir/chrome.log" 2>&1 &
pid=$!
if ! node "$ROOT/capture.mjs" "$profile" "$url" "$out" "$receipt" "$w" "$h" "$shaA" "$shaC";then tail -20 "$dir/chrome.log";exit 1;fi
