"""Verify frozen data, not rerun modeling; compact role-local source/evidence manifest."""
from pathlib import Path
import json,hashlib,shutil
import cv2,numpy as np
D=Path(__file__).resolve().parent;H=D/'handoff'
O=Path(__import__('os').environ['ANIMAKE_PILOT_ROUND2_WORK']);A=Path(__import__('os').environ['ANIMAKE_PILOT_Q1_SOURCE_WORK'])
R=Path(__import__('os').environ['ANIMAKE_REPO'])
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not any(H.iterdir()),'empty source-handoff required'
def verify_manifest(root,p):
 for line in p.read_text().splitlines():
  x,f=line.split(maxsplit=1);f=f.strip().lstrip('*');assert sha(root/f)==x,(str(root/f),x)
locks=[D/'prefit-source.sha256',D/'role-local-protocol.sha256',D/'terminal-only-protocol.sha256',D/'terminal-role-prefit.sha256',D/'terminal-edit-source.sha256']
for p in locks:verify_manifest(D,p)
for p in ['protocol.sha256','face-prefit.sha256','face-qualification.sha256','target-prefit.sha256']:verify_manifest(D/'prospective',D/'prospective'/p)
x=(D/'source/before-normal-check.sha256').read_text().split()[0];assert sha(D/'source/one_terminal_edit-before-normal-check.py')==x
rows=[];v=R/'tasks/pilot/inputs/turntables/gemini-head-hair-bare-body.mp4';source_sha=sha(v)
cap=cv2.VideoCapture(str(v))
for root in [D,D/'prospective']:
 q=json.loads((root/'source-roster.json').read_text());assert q['sourceSHA']==source_sha
 for r in q['roster']:
  f=r['frame'];cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,pix=cap.read();assert ok and list(pix.shape[:2][::-1])==r['dimensions']
  assert hashlib.sha256(pix.tobytes()).hexdigest()==r['pixelBGRSHA']
  p=root/f'source/frame{f}.png';assert sha(p)==r['encodedSHA'] and np.array_equal(cv2.imread(str(p)),pix)
  rows.append({'frame':f,'pixelBGRSHA':r['pixelBGRSHA'],'encodedRetainedSHA':r['encodedSHA'],'matched':True})
cap.release()
old=O/'stage/pilot-motion.glb';new=D/'results/pilot-terminal-local.glb';q=json.loads((D/'results/terminal-edit-receipt.json').read_text());assert sha(old)==q['sourceSHA'] and sha(new)==q['candidateSHA']
qa=json.loads((D/'results/target-exact-pose-qa.json').read_text());assert qa['noNovelCrossAll11'] and qa['candidateSHA']==sha(new)
a=json.loads((D/'results/qa-terminal-local.json').read_text());b=json.loads((O/'stage/qa-motion.json').read_text())
assert a['T']==b['T']==58407 and a['V']==b['V']==39528 and a['poses']==b['poses']
assert len(qa['actualTargetStates'])==11 and all(r['allOtherNativePosedPartsExact']==219 and r['oldStrictTargetCrossPairs']==r['newStrictTargetCrossPairs']==r['oldTargetSelfPairs']==r['newTargetSelfPairs']==0 for r in qa['actualTargetStates'])
deps={}
for root,files in [(O,['stage/pilot-motion.glb','stage/hair-guides-v3.json','stage/hair-v3.json','stage/qa-motion.json','stage/actual-comparison-receipt.json','stage/art-comparison-receipt.json','stage/bust-view.json','stage/motion-close-view.json','stage/viewer.js','qa-native.py','views/bust-final-stock.png','views/motion-after-stock.png','views/actual-bust-comparison.jpg','handoff-round2/manifest.sha256']),(A,['source-roster.json','observations.json','prefit.sha256','source-result.json','source-terminal-diagnostic.json','manifest.sha256']),(R,['base/qa/render_views.py','base/qa/posed_glb.py','base/qa/strict_crossing_gate.py','base/fit/calibrated_measurements.py']),(Path(__import__('os').environ['ANIMAKE_LEGACY_CAPTURE_ROOT']),['src/capture_local_cdp.mjs'])]:
 for f in files:deps[str(root/f)]=sha(root/f)
for f in json.loads((O/'stage/actual-comparison-receipt.json').read_text())['sourceFrames']:
 for k in ['source','motion']:
  p=O/f'views/{k}-mask-f{f["frame"]}.png';deps[str(p)]=sha(p)
native=json.loads((D/'results/fixed-native-comparison.json').read_text());assert native['candidateSHA']==sha(new) and native['baselineSHA']==sha(old)
for p in [D/'views/candidate-bust-stock.png',D/'views/candidate-motion-stock.png']:
 assert sha(p) in (D/'logs'/(p.stem+'-capture.log')).read_text() and sha(new) in (D/'logs'/(p.stem+'-capture.log')).read_text()
include="""README.md extract_frames.py annotation/grids.py annotation/source-contact-sheet.jpg source-roster.json observations-fresh.json qualify_fresh.py prefit-source.sha256 results/fresh-source-qualification.json results/qualify.log
prospective/protocol.md prospective/protocol.sha256 prospective/extract_frames.py prospective/source-roster.json prospective/face_grids.py prospective/tip_grids.py prospective/face-observations.json prospective/face-prefit.sha256 prospective/face-qualification.sha256 prospective/face_only_qualify.py prospective/results/face-qualification-frozen.json prospective/target-observations.json prospective/evaluate_targets.py prospective/target-prefit.sha256 prospective/results/fresh-horizontal-qualification.json
role-local-protocol.md role-local-protocol.sha256 native_preflight.py results/native-preflight.json results/native-preflight.log terminal-only-protocol.md terminal-only-protocol.sha256 terminal-role-prefit.sha256 native_terminal_preflight.py results/native-terminal-preflight.json results/native-terminal-preflight.log source/one_terminal_edit-before-normal-check.py source/before-normal-check.sha256 one_terminal_edit.py terminal-edit-source.sha256 results/terminal-edit-receipt.json results/terminal-edit.log target_pair_qa.py results/target-exact-pose-qa.json results/target-pair-qa.log results/qa-terminal-local.json results/qa-native.log actual_comparison_board.py results/actual-native-geometry-projection.json results/actual-local-candidate-projection.json results/actual-local-edit-comparison.jpg fixed_native_comparison.py results/fixed-native-comparison.json results/actual-local-native-stock-comparison.jpg capture-local.sh views/candidate-motion-stock.png logs/candidate-bust-stock-capture.log logs/candidate-motion-stock-capture.log""".split()
include += [str(p.relative_to(D))for p in sorted((D/'views').glob('terminal-mask-f*.png'))]
for f in include:
 p=H/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(D/f,p)
out={'role':'Pilot','kind':'supplemental role checkpoint, conditional X-only, all prior failed gates retained, one exact physical candidate, no art acceptance or production promotion','toolkitCommitAtRoleLaunch':'09860945e0aeff62bc9b5384dfb91a278fa96e90','sourceVideoSHA':source_sha,'verifiedFreshFrames':rows,'nativeBaseline':{'path':str(old),'sha256':sha(old)},'nativeCandidate':{'path':str(new),'sha256':sha(new)},'priorDependencies':deps,'chronology':'Original strict all-five camera gate failed; new face-only abstention protocol locked before target observations. Broad t>.82 native prefit failed with no candidate output; separate authorized terminal-only t>.90 protocol qualified. Original normal routine aborted pre-export on non-horizontal actual section; corrected actual incident-frame normal transport only. No further geometry variant. All11 actual role QA pose entries exact prior, target direct all219 pair counts exact0→0.','normalPreexportFailure':{'maxActualNonhorizontalPairedRowYVariationM':.00036275386810302734,'failedScriptSHA':x,'exportedCandidateCount':0},'strictScope':'11 sampled native states, strict noncoplanar intersection; not continuous/swept or full art quality','physicalCandidateCount':1}
(H/'seal.json').write_text(json.dumps(out,indent=2)+'\n')
(H/'seal_handoff.py').write_bytes((D/'seal_handoff.py').read_bytes())
paths=sorted(p for p in H.rglob('*')if p.is_file());(H/'manifest.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(H)}\n'for p in paths))
verify_manifest(H,H/'manifest.sha256')
print('Manifest',sha(H/'manifest.sha256'),len(paths),'files',sum(p.stat().st_size for p in paths),'bytes; candidate',sha(new),'seal',sha(H/'seal.json'))
