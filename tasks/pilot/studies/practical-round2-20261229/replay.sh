#!/usr/bin/env bash
# Actual source replay of the main selected WIP and prior-assisted controls only.
# Input arguments are explicit to avoid mutating any canonical worktree/original evidence.
set -euo pipefail
if [ "$#" -lt 3 ]; then echo "Usage: replay.sh EXACT_REPO DONOR_ARCHIVE_DIR NEW_WORKDIR [--art]"; exit 2; fi
H="$(cd "$(dirname "$0")" && pwd)"; R="$(realpath "$1")"; A="$(realpath "$2")"; W="$3"; ART="${4:-}"
test "$(git -C "$R" rev-parse HEAD)" = 09860945e0aeff62bc9b5384dfb91a278fa96e90
test ! -e "$W"
mkdir -p "$W/stage" "$W/views" "$W/logs"
W="$(realpath "$W")"
cp "$H"/code/*.py "$H"/code/*.mjs "$H"/code/capture.sh "$W/"
cp -r "$H"/code/source "$H"/code/donor_helpers "$W/"
cp "$H"/camera/*.json "$W/stage/"
ln -s "$A" "$W/donor_helpers/private"
P="${ANIMAKE_PYTHON:-$R/.venv/bin/python}"
export OPENBLAS_NUM_THREADS=1
# The archived donor import is relative to the copied local donor_helpers directory.
"$P" - "$W" "$R" "$A" "$H" <<'PY'
import sys,json,hashlib,zipfile,cv2
from pathlib import Path
W,R,A,H=map(Path,sys.argv[1:])
source=json.loads((H/'receipts/inputs.json').read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for q in source['actualReferences']:
 assert sha(R/'tasks/pilot/inputs'/q['path'])==q['sha256'],q['path']
assert sha(R/'tasks/pilot/exports/presentation-r212-r216.glb')==source['sourceRolePrior']['sha']
for f,expected in [('Akane_1.1_patch.zip',source['donor']['patchArchiveSHA']),('akane_ver1.0.zip',source['donor']['baseArchiveSHA'])]:
 assert sha(A/f)==expected,f
with zipfile.ZipFile(A/'akane_ver1.0.zip') as z:
 candidates=[p for p in z.namelist()if p.endswith('/EX3_Body1.png')or p=='EX3_Body1.png']
 raw=[z.read(p)for p in candidates if z.getinfo(p).file_size>0]
 exact=[r for r in raw if hashlib.sha256(r).hexdigest()==source['donor']['nativeAtlasSHA']];assert len(exact)>=1
 (W/'stage/atlas-original.png').write_bytes(exact[0])
c=cv2.VideoCapture(str(R/'tasks/pilot/inputs/turntables/gemini-head-hair-bare-body.mp4'))
for q in source['sourceFrames']:
 f=int(Path(q['filename']).stem.replace('frame',''));c.set(cv2.CAP_PROP_POS_FRAMES,f);ok,a=c.read();assert ok
 dst=W/'views'/q['filename'];assert cv2.imwrite(str(dst),a);assert sha(dst)==q['SHA'],q['filename']
PY
cd "$W"
# Preserve exact art variant original code locally before switching to V3 for principal replay.
mkdir -p art-original
cp head-build.py hair-guides.py hair-build.mjs export-native.py art-original/
cp source/head-build-v3.py head-build.py
cp source/hair-guides-v3.py hair-guides.py
cp source/hair-build-v3.mjs hair-build.mjs
cp source/export-native-v3.py export-native.py
node body-build.mjs "$R"
node stage/body-run.mjs stage/body-third.json
"$P" head-build.py "$R"
"$P" details.py
"$P" hair-guides.py
node hair-build.mjs "$R"
"$P" export-native.py "$R" full
echo "8f27b73a764e054918861c8aa4788a856c64c61da063ae3512f2eb28fdc5f744  stage/pilot-round2.glb"|sha256sum -c
"$P" motion-weight-pass.py
echo "2f42c32feb0562c929f972d9634cc75b6a90155dcb9e8071fdbaf9d7b7a571d9  stage/pilot-motion.glb"|sha256sum -c
"$P" qa-native.py "$R" stage/pilot-motion.glb stage/qa-motion.json
"$P" donor-contact-audit.py "$R"
"$P" prior-hair-select.py "$R"
"$P" prior-hair-export.py "$R"
echo "5497a3cad96ca92a4e94db6a96bb8551a6648c1989fa8b89facf382228c18596  stage/pilot-prior-assisted.glb"|sha256sum -c
"$P" qa-native.py "$R" stage/pilot-prior-assisted.glb stage/qa-prior-assisted.json
"$P" prior-hair-contact-diagnose.py "$R"
"$P" prior-hair-host-repair.py "$R"
echo "3e52c1258ed6b386579b25a45a0ae43aab7c6b3656a6c977ce8d76575ddf92e1  stage/pilot-prior-repair.glb"|sha256sum -c
"$P" qa-native.py "$R" stage/pilot-prior-repair.glb stage/qa-prior-repair.json
"$P" prior-visible-contact.py "$R"
if [ "$ART" = --art ];then
 cp art-original/*.py art-original/*.mjs ./
 "$P" head-build.py "$R"
 "$P" hair-guides.py
 node hair-build.mjs "$R"
 "$P" export-native.py "$R" art
 echo "9c8868504eb1ea1d59b4350233ca7828a7e3912a12a9987d16aed95a1531ae37  stage/pilot-art.glb"|sha256sum -c
 "$P" qa-native.py "$R" stage/pilot-art.glb stage/qa-art.json
fi
printf '%s\n' "Actual primary result and controlled comparison exact expected GLBs. Original handoff untouched."
