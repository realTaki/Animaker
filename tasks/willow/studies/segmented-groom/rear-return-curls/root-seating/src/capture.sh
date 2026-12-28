#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="$1"
if [ "$mode" = six ]; then W=1770; H=1870; out=dist/actual-G43-current-crossings.png; else W=2040; H=1720; out=dist/actual-root-local.png; fi
node_modules/.bin/esbuild "src/$([ "$mode" = six ] && echo viewer-six || echo diagnostic).ts" --bundle --outfile="dist/viewer-$mode.js" --log-level=error
profile=$(mktemp -d /home/ubuntu/snap/chromium/common/willow-root-seat62.XXXXXX)
file="$profile/page.html"
HEAD=dist/head.glb; GROOM=dist/willow-segmented-G43-fixed-pigment.glb; BASE=dist/willow-segmented-G42-fixed-pigment.glb
python3 - "$file" "$HEAD" "$GROOM" "$BASE" "dist/viewer-$mode.js" "$mode" <<'PY'
import sys,base64
from pathlib import Path
file,head,groom,base,js=map(Path,sys.argv[1:6]);mode=sys.argv[6];items=[('head',head),('groom',groom)]+([('baseline',base)] if mode=='local' else [])
file.write_text('<html><head><title>loading</title></head><body>'+''.join(f'<script type="application/octet-stream" id="{k}">'+base64.b64encode(p.read_bytes()).decode()+'</script>' for k,p in items)+'<script>'+js.read_text()+'</script></body></html>')
PY
chromium --headless --no-sandbox --disable-dev-shm-usage --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --enable-webgl --window-size="$W,$H" --hide-scrollbars --disable-background-networking --disable-default-apps --remote-debugging-address=127.0.0.1 --remote-debugging-port=0 --user-data-dir="$profile/chrome" "file://$file" > "dist/chrome-$mode.log" 2>&1 &
pid=$!; trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
eh=$(sha256sum "$HEAD"|cut -d' ' -f1);eg=$(sha256sum "$GROOM"|cut -d' ' -f1);eb=$(sha256sum "$BASE"|cut -d' ' -f1)
if [ "$mode" = six ]; then eb=""; fi
node src/capture-check-baseline.mjs "$profile/chrome" "$out" "file://$file" "$eg" "$W" "$H" "$eh" "$eb" | tee "dist/capture-$mode-receipt.log"
wait "$pid" 2>/dev/null || true
# Only ephemeral profile created by this script.
rm -rf -- "$profile"
