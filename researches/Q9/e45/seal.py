from pathlib import Path
from datetime import datetime,timezone
import json,os,shutil
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from source import D,EXPECTED,PATHS,S
J=lambda p:json.load(open(D/p))
U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
for name in ('prereg.sha256','dependency-pins.sha256','observation-freeze.sha256','fit-source-repair-freeze.sha256','fit-freeze.sha256','candidate-freeze.sha256'):
 for line in (D/name).read_text().splitlines():
  h,p=line.split(maxsplit=1);assert S(D/p)==h,(name,p)
assert all(S(p)==EXPECTED[k]for k,p in PATHS.items())
r=J('final-result.json');fit=J('fit-result.json');q=J('qualification.json');cr=J('candidate-receipt.json');b=J('held-render/receipt.json');diag=J('residual-diagnostic.json')
assert r['passed']==4 and r['total']==7 and not r['strictPass']
for k,f in [('actualPreregSHA256','prereg.sha256'),('actualCandidateFreezeSHA256','candidate-freeze.sha256'),('actualCandidateReceiptSHA256','candidate-receipt.json'),('actualFitResultSHA256','fit-result.json'),('actualPreConsumerGeometryResultSHA256','result.json'),('actualNativeConsumerReceiptSHA256','held-render/receipt.json')]:assert r[k]==S(D/f)
assert diag['actualResultSHA256']==S(D/'final-result.json')
for k,v in cr['arms'].items():assert S(D/'candidates'/f'{k}.glb')==v['actualCandidateSHA256']==b['inputSHA256'][k]
assert b['inputSHA256']['Target']==EXPECTED['native']
for n,s in r['actualPrivateWitnessSHA256'].items():assert S(D/'private-held'/n)==s
assert len(b['actualFrameNPZSHA256'])==18
for n,s in b['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{n}.npz')==s
assert len(set(diag['actualDirectDiagnosticPoseSourceGeometrySHA256'].values()))==4
assert fit['arms']['B']['best']['coefficients'][1:]==[0,0]
# Exact repeat qualification on held camera, report no re-evaluation changes.
from raster import frame
import numpy as np
c=J('config.json');x=frame(c['trainingCameras'][0]);y=frame(next(k for k in c['heldCameras']if k['id']=='other-side'));assert np.max(np.abs(np.array(x)-np.array(y)))<1e-15
m={a:{'allFive':float(np.mean([v['arms'][a]['actualHeldROIVisibleIoU']for v in r['actualHeldMasks']])), 'fourNewOnly':float(np.mean([v['arms'][a]['actualHeldROIVisibleIoU']for v in r['actualHeldMasks']if v['actualHeldCamera']['id']!='other-side']))}for a in 'AB'}
assets=['actual-highheels-compact.jpg','actual-highheels-all.jpg','actual-highheels-residual.jpg','actual-highheels-held-masks.png']
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
rec={'id':'Q9/e45 actual withheld author Highheels approximation from different native function basis','disposition':'4/7 strict reject. Both extra shape coefficients choose 0. True neutral→scalar major initial shape improvement; B versus competent scalar gain small, actual heel physical error and four new source view aggregate remain outside gates. Native identity, actual four source-relative contact and readback pass only scoped.','actualAuthorSourceDriftNone':True,'actualSourceSHA256':EXPECTED['native'],'sourceLicense':'CC0 creator source https://booth.pm/ja/items/8268676; original earlier 3 invalid skin rows fixed by prior exact source lineage','actualCandidateSHA256':{a:v['actualCandidateSHA256']for a,v in cr['arms'].items()},'actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualObservationFreezeSHA256':S(D/'observation-freeze.sha256'),'actualOriginalFitSourceRepairFreezeSHA256':S(D/'fit-source-repair-freeze.sha256'),'actualFitFreezeSHA256':S(D/'fit-freeze.sha256'),'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualFitResultSHA256':S(D/'fit-result.json'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualGeometryFirstResultSHA256':S(D/'result.json'),'actualOrdinaryNativeCaptureSHA256':S(D/'held-render/receipt.json'),'actualFinalResultSHA256':S(D/'final-result.json'),'actualResidualDiagnosticSHA256':S(D/'residual-diagnostic.json'),'actualRendererBundleSHA256':S(D/'viewer.bundle.js'),'actualAssetsSHA256':{n:S(D/n)for n in assets},'actualCameraIndependenceQualification':{'originalLockedFiveViewsUnchanged':True,'trainingSideRepeatedInEvaluation':'other-side yaw270 equals training side -X with identical fixed orthographic target/span','newCameraCount':4,'repeatedTrainingCameraCount':1,'actualMeanIoU':m,'strictResultUnchanged':True},'actualDistinctSourcePoseCount':4,'startUTC':start,'actualQualifierUTC':U('qualification.json'),'actualPreregUTC':(D/'prereg.utc').read_text().strip(),'actualObservationFreezeUTC':(D/'observation-freeze.utc').read_text().strip(),'actualFitterRepairFreezeUTC':U('fit-source-repair-freeze.sha256'),'actualFitFreezeUTC':(D/'fit-freeze.utc').read_text().strip(),'actualCandidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'actualFirstGeometryScoreUTC':U('result.json'),'actualCaptureUTC':U('held-render/receipt.json'),'actualFinalScoreUTC':U('final-result.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualToolMeasuredSeconds':{'fit':{a:v['actualFitWallSeconds']for a,v in fit['arms'].items()},'heldGeometryAndPhysical':r['actualGeometryAndEvaluationWallSeconds'],'ordinaryStockThreeCapture':b['wallSeconds']},'actualTimingScope':'Wall includes source qualification, implementation, observation, approved pre-forward failure repair and parent approval/review, fitting, export, held/native evaluation, board production. Tool-specific timers recorded separately where present; approval and review intervals not separately timed. Geometry and render overlapped.','actualRawPrivateWitnessAndFrameHashesReadBack':True,'actualAuthorVisualScope':'Personally inspected compact native source/approximation actual color/clay/wire and maximum residual marker on same camera. Similar coarse shape but actual heel mismatch. Actual stock direct native coordinate identity verified; no art verdict.'}
(D/'run-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import Image,display\nP=Path('.');J=lambda n:json.load(open(P/n));r=J('run-receipt.json');e=J('final-result.json');f=J('fit-result.json');q=J('qualification.json');w=J('residual-diagnostic.json');c=J('candidate-receipt.json')\nassert hashlib.sha256((P/'final-result.json').read_bytes()).hexdigest()==r['actualFinalResultSHA256']\ndef show(n):\n assert hashlib.sha256((P/n).read_bytes()).hexdigest()==r['actualAssetsSHA256'][n];display(Image(filename=str(P/n)))\nprint(r['disposition']);print('Actual source qualification',q);print('Pre-proposal single-line repair',J('fit-main-name-repair.json'));print('Actual best fit', {a:{'best':v['best'],'proposal_count':v['actualUniqueForwardEvaluations'],'wall':v['actualFitWallSeconds']} for a,v in f['arms'].items()});print('Final strict gates',e['gates'])", 
"print('Actual original neutral vs true author shape',e['actualOriginalNeutralVsAuthorTarget']);print('Exact original native binary proof',e['actualExactNativeReadback']);print('Four source pose actual correspondence, physical pair/degenerate gates',e['actualRestAndHeldNativePoses']);print('Actual residual localization',w);show('actual-highheels-residual.jpg')",
"print('Camera qualification',r['actualCameraIndependenceQualification']);print('Five frozen evaluation masks',e['actualHeldMasks']);show('actual-highheels-held-masks.png');print('Actual independent native standard consumer parity',e['actualOrdinaryConsumerCases']);show('actual-highheels-compact.jpg')",
"print('Actual receipt',r);show('actual-highheels-all.jpg')"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None,(i,z.error_before_exec,z.error_in_exec)
 outs=[]
 if cap.stdout:outs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:outs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:outs.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=outs))
nbf.write(nb,D/'experiment.ipynb');H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','protocol.md','config.json','registry-check.json','qualification.json','qualification.log','dependency-pins.sha256','prereg.sha256','prereg.utc','start.utc','allowed/training-observations.json','observation-freeze.sha256','observation-freeze.utc','observation.log','fit.log','fit-repaired.log','fit-main-name.patch','fit-main-name-repair.json','fit-source-repair-freeze.sha256','fit-result.json','fit-freeze.sha256','fit-freeze.utc','candidate-receipt.json','candidate-freeze.sha256','candidate-freeze.utc','export.log','evaluation.log','result.json','final-result.json','held-render/receipt.json','capture.log','run-receipt.json','residual-diagnostic.json','render-config.json','viewer.mjs','viewer.bundle.js','experiment.ipynb',*assets]+[p.name for p in D.glob('*.py')if p.name!='glb.py']
for n in sorted(set(files)):
 (H/n).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['actualWallElapsedSeconds'])
