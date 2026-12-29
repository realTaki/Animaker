#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ANIMAKE_CHROMIUM_TMP_ROOT:?Set the authorized headless Chromium temporary directory}"
src="$(realpath "$1")"; file=$(mktemp "${ANIMAKE_CHROMIUM_TMP_ROOT}/willow-rear-return62-XXXXXX.html");cp viewer.html "$file"
profile=$(mktemp -d "${ANIMAKE_CHROMIUM_TMP_ROOT}/willow-rear-return62-cdp-XXXXXX")
a=$(sha256sum candidate.glb|cut -d' ' -f1);b=$(sha256sum "$src"|cut -d' ' -f1)
chromium --headless --no-sandbox --disable-dev-shm-usage --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --enable-webgl --window-size=1500,676 --hide-scrollbars --disable-background-networking --disable-default-apps --remote-debugging-address=127.0.0.1 --remote-debugging-port=0 --user-data-dir="$profile" "file://$file" >chrome.log 2>&1 &
pid=$!;trap 'kill "$pid" 2>/dev/null || true; rm -f "$file"' EXIT
node capture.mjs "$profile" stock-pairs.png "file://$file" "$a" 1500 676 "$b" |tee capture.log
kill "$pid" 2>/dev/null || true;wait "$pid" 2>/dev/null || true
rm -rf -- "$profile"
