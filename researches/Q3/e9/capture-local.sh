#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
file="$HOME/snap/chromium/common/animake-Q3e9-actual-$(date +%s%N).html"
python3 make_viewer.py --html "$file"
profile=$(mktemp -d "$HOME/snap/chromium/common/q3e9-actual-profile-XXXXXX")
chromium --headless --no-sandbox --disable-dev-shm-usage --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --enable-webgl --window-size=1760,1320 --hide-scrollbars --disable-background-networking --disable-default-apps --remote-debugging-address=127.0.0.1 --remote-debugging-port=0 --user-data-dir="$profile" "file://$file" >run/actual-chrome.log 2>&1 &
pid=$!; trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -f "$file"' EXIT
node capture.mjs "$profile" run/actual-stock.png "file://$file" run/viewer-glb-manifest.json >run/capture-receipt.json
kill "$pid" 2>/dev/null || true;wait "$pid" 2>/dev/null || true
if ! pgrep -f -- "--user-data-dir=$profile" >/dev/null; then rm -rf -- "$profile";fi
cat run/capture-receipt.json
