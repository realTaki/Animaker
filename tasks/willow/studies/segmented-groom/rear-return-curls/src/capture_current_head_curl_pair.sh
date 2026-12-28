#!/usr/bin/env bash
set -euo pipefail
cd "${WILLOW_EXTERNAL_RUN:?set external replay directory}"
id="$1";mode="${2:-crossings}"
if [ "$mode" = crossings ]; then W=1770; H=1870; else W=960; H=600; fi
HEAD="${WILLOW_CURRENT_HEAD_GLB:?set exact current head GLB}"
GROOM="dist/willow-segmented-$id-fixed-pigment.glb"
headsha=$(sha256sum "$HEAD" | cut -d' ' -f1); expected=$(sha256sum "$GROOM" | cut -d' ' -f1)
test "$headsha" = 00f8b9b026306a58c9213d785501ead85c908a7e5132d33970f71772aac71ed1
file="${WILLOW_CHROMIUM_ROOT:?set authorized browser temporary directory}/willow-G40-paired-$id-$mode.html"
python3 - "$file" "$HEAD" "$GROOM" "dist/viewer-$mode.js" <<'PY'
import sys,base64
from pathlib import Path
file,head,groom,js=map(Path,sys.argv[1:])
file.write_text('<html><head><title>loading</title></head><body>'+''.join(f'<script type="application/octet-stream" id="{k}">'+base64.b64encode(p.read_bytes()).decode()+'</script>' for k,p in [('head',head),('groom',groom)])+'<script>'+js.read_text()+'</script></body></html>')
PY
profile=$(mktemp -d "${WILLOW_CHROMIUM_ROOT:?set authorized browser temporary directory}/willow-G40-paired-$id-$mode-XXXXXX")
chromium --headless --no-sandbox --disable-dev-shm-usage --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --enable-webgl --window-size="$W,$H" --hide-scrollbars --disable-background-networking --disable-default-apps --remote-debugging-address=127.0.0.1 --remote-debugging-port=0 --user-data-dir="$profile" "file://$file" > "dist/chrome-$id-current-$mode.log" 2>&1 &
pid=$!;trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -f "$file"' EXIT
node src/capture_local_cdp.mjs "$profile" "dist/actual-$id-current-$mode.png" "file://$file" "$expected" "$W" "$H" "$headsha" | tee "dist/capture-$id-current-$mode-receipt.log"
kill "$pid" 2>/dev/null || true;wait "$pid" 2>/dev/null || true
# Dedicated ephemeral profile created by this command only; ensure process closed.
if ! pgrep -f -- "--user-data-dir=$profile" >/dev/null; then rm -rf -- "$profile"; fi
