#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
file="$HOME/snap/chromium/common/animake-Q9e10-actual-$(date +%s%N).html"
python3 make_viewer.py --html "$file" --fit fit --manifest fit/viewer-glb-manifest.json
profile=$(mktemp -d "$HOME/snap/chromium/common/q9e10-actual-profile-XXXXXX")
chromium --headless --no-sandbox --disable-dev-shm-usage --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --enable-webgl --window-size=2520,1350 --hide-scrollbars --disable-background-networking --disable-default-apps --remote-debugging-address=127.0.0.1 --remote-debugging-port=0 --user-data-dir="$profile" "file://$file" >fit/actual-chrome.log 2>&1 &
pid=$!; trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -f "$file"' EXIT
node capture.mjs "$profile" fit/actual-stock.png "file://$file" fit/viewer-glb-manifest.json >fit/capture-receipt.json
kill "$pid" 2>/dev/null || true;wait "$pid" 2>/dev/null || true
if ! pgrep -f -- "--user-data-dir=$profile" >/dev/null; then rm -rf -- "$profile";fi
cat fit/capture-receipt.json
