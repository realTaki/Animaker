#!/bin/bash
set -euo pipefail
cd "${ANIMAKE_PILOT_ROUND2_WORK:?Set the external replay workspace}"
F="$1"; config="$2"; name="$3"; size="$(python3 -c 'import json,sys;x=json.load(open(sys.argv[1]));print(x["width"],x["height"])' "$config")"; read W H <<<"$size"
dir=$(mktemp -d "${BROWSER_WORK_DIR:?Set the browser-visible temporary directory}/pilot-round2-captureXXXXXX");file="$dir/preview.html"
python3 - "$file" "$F" "$config" <<'PY'
import sys,base64
from pathlib import Path
p,f,c=map(Path,sys.argv[1:])
p.write_text('<html><head><title>loading</title></head><body><script type="application/octet-stream" id="groom">'+base64.b64encode(f.read_bytes()).decode()+'</script><script type="application/json" id="config">'+c.read_text()+'</script><script>'+Path('stage/viewer.js').read_text()+'</script></body></html>')
PY
sha=$(sha256sum "$F"|cut -d' ' -f1)
chromium --headless --no-sandbox --disable-dev-shm-usage --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --enable-webgl --disable-background-networking --disable-default-apps --window-size="$W,$H" --hide-scrollbars --remote-debugging-address=127.0.0.1 --remote-debugging-port=0 --user-data-dir="$dir/profile" "file://$file" >"logs/$name-chrome.log" 2>&1 &
pid=$!;trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -f "$file"' EXIT
node "${ANIMAKE_CAPTURE_CDP:?Set the exact local CDP helper path}" "$dir/profile" "views/$name.png" "file://$file" "$sha" "$W" "$H" |tee "logs/$name-capture.log"
kill "$pid" 2>/dev/null||true;wait "$pid" 2>/dev/null||true
if ! pgrep -f -- "--user-data-dir=$dir/profile" >/dev/null; then rm -rf -- "$dir"; fi
