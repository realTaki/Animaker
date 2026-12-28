#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
F=${1:-candidate.glb}; name=${2:-initial}
BROWSER_WORK_DIR=${BROWSER_WORK_DIR:?Set an existing authorized Chromium working directory}
file=$(mktemp "$BROWSER_WORK_DIR/pilot-rebuild62-$name-XXXXXX.html")
python3 - "$file" "$F" "${VIEWER_JS:-viewer.js}" <<'PY'
import sys,base64
from pathlib import Path
p,a,j=map(Path,sys.argv[1:]);p.write_text('<html><head><title>loading</title></head><body><script type="application/octet-stream" id="groom">'+base64.b64encode(a.read_bytes()).decode()+'</script><script>'+j.read_text()+'</script></body></html>')
PY
sha=$(sha256sum "$F" |cut -d' ' -f1)
profile=$(mktemp -d "$BROWSER_WORK_DIR/pilot-rebuild62-$name-XXXXXX")
chromium --headless --no-sandbox --disable-dev-shm-usage --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --enable-webgl --window-size=1680,1500 --hide-scrollbars --disable-background-networking --disable-default-apps --remote-debugging-address=127.0.0.1 --remote-debugging-port=0 --user-data-dir="$profile" "file://$file" > "$name-chrome.log" 2>&1 &
pid=$!;trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -f "$file"' EXIT
node ./capture_local_cdp.mjs "$profile" "$name.png" "file://$file" "$sha" 1680 1500 | tee "$name-capture.log"
kill "$pid" 2>/dev/null || true;wait "$pid" 2>/dev/null || true
if ! pgrep -f -- "--user-data-dir=$profile" >/dev/null; then rm -rf -- "$profile"; fi
