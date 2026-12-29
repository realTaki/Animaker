from pathlib import Path
import json,hashlib,os,shutil
from datetime import datetime,timezone
import numpy as np
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();J=lambda f:json.load(open(D/f));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
for f in ('source-prequalification-lock.sha256','prereg.sha256','candidate-freeze.sha256'):
 for line in (D/f).read_text().splitlines():
    h,p=line.split(maxsplit=1);assert S(D/p)==h
r=J('result.json');f=J('fit-result.json');q=J('qualification.json');l=J('source-lineage.json');v=J('visual-camera-receipt.json')
assert r['passed']==4 and r['total']==5 and not r['strictPass']
for k,p in [('actualPreregSHA256','prereg.sha256'),('actualQualificationSHA256','qualification.json'),('actualCandidateFreezeSHA256','candidate-freeze.sha256'),('actualFitResultSHA256','fit-result.json'),('actualSourceLineageSHA256','source-lineage.json')]:assert r[k]==S(D/p)
assert v['actualResultSHA256']==S(D/'result.json')
for k,x in l['roles'].items():
 assert S(D/'observed'/f'{k}.npz')==x['actualObservedSanitizedNPZSHA256']==f['roles'][k]['actualInputSHA256']
 assert S(D/'evaluator-private'/f'{k}.npz')==x['actualPrivateEvaluatorTruthNPZSHA256']==r['roles'][k]['actualPrivateTrueNativePolygonPairingSHA256']
 for a,y in f['roles'][k]['arms'].items():assert S(D/'candidate-metadata'/f'{k}-{a}.npz')==y['actualCandidateMetadataSHA256'] and y['actualSolverAcceptance']and y['actualMIPGap']==0
assets=['actual-native-quad-pairing.jpg','actual-native-quad-detail.jpg'];assert all(S(D/n)==v['actualFigureSHA256'][n]for n in assets)
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
rec={'id':'Q9/e57 actual native authored quad identity grouping from triangulated native CC0 source','disposition':'4/5 strict reject. Actual UV cue improves correct native source quad identity by macro2.10pp and both role metrics; Hair_back still85.37% precision/78.86% recall misses absolute gates; substantial wrong pairs remain, no source geometry edit or reliable native quad reconstruction.','actualOriginalNativeFBXSHA256':l['actualOriginalFBXSHA256'],'actualAuthorizedOriginalArchiveSHA256':l['actualOriginalArchiveSHA256'],'actualSourceLineageSHA256':S(D/'source-lineage.json'),'actualSourcePrequalificationLockSHA256':S(D/'source-prequalification-lock.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualPreregSHA256':S(D/'prereg.sha256'),'actualFitResultSHA256':S(D/'fit-result.json'),'actualFrozenCandidateMetadataSHA256':S(D/'candidate-freeze.sha256'),'actualSourceCandidatePrivateMetadataHashes':{k:{a:z['actualCandidateMetadataSHA256']for a,z in vv['arms'].items()}for k,vv in f['roles'].items()},'actualAllPrivateTruthAndCandidateHashesReadback':True,'actualResultSHA256':S(D/'result.json'),'actualVisualCameraReceiptSHA256':S(D/'visual-camera-receipt.json'),'actualAssetSHA256':{n:S(D/n)for n in assets},'actualSourceScope':'Native mesh named Body is actual head-sized original source component, not full body; actual Hair_back separate source native hair. Actual deterministic original native fan triangulation, no new shapes or source polygon edit.','actualVisualScope':'Personally inspected source native true quad wire, geometry-only and UV candidate metadata overlays. Red wrong native pairing marks concentrated eyes/mouth and hair tip/crown; underlying actual original triangle shape unchanged, no model art acceptance.','startUTC':start,'actualSourceQualifierUTC':U('qualification.json'),'actualPreregUTC':(D/'prereg.utc').read_text().strip(),'actualCandidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'actualResultUTC':U('result.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualMeasuredSolveWallSeconds':{k:{a:v['actualSolveWallSeconds']for a,v in y['arms'].items()}for k,y in f['roles'].items()},'actualSharedCostPreparationWallSeconds':{k:y['actualSharedCostPreparationWallSeconds']for k,y in f['roles'].items()},'actualIndependentTruthEvaluationSeconds':r['actualEvaluationWallSeconds']}
(D/'run-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import Image,display\nP=Path('.');J=lambda f:json.load(open(P/f));r=J('run-receipt.json');e=J('result.json');q=J('qualification.json');f=J('fit-result.json');l=J('source-lineage.json')\nassert hashlib.sha256((P/'result.json').read_bytes()).hexdigest()==r['actualResultSHA256']\ndef show(n):\n assert hashlib.sha256((P/n).read_bytes()).hexdigest()==r['actualAssetSHA256'][n];display(Image(filename=str(P/n)))\nprint(r['disposition']);print('Actual source and private author pairing lineage',l);print('Source-only actual eligibility',q);print('Actual locked input scoring config',J('fit-config.json'));print('Actual strict gates',e['gates'])","print('Actual deterministic optimization results',f);print('Actual original-author pair identity metrics and wrongly merged standalone native triangle counts',e['roles']);print('Actual macro true native pair precision',e['actualMacroPrecision']);show('actual-native-quad-pairing.jpg')","print('Actual source visual projection receipt',J('visual-camera-receipt.json'));show('actual-native-quad-detail.jpg');print('Exact source-only receipt',r)"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None
 outs=[]
 if cap.stdout:outs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:outs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:outs.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=outs))
nbf.write(nb,D/'experiment.ipynb');H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','protocol.md','registry-check.json','qualify-config.json','source-prequalification-lock.sha256','source-prequalification-lock.utc','source-lineage.json','input-builder.log','qualification.json','qualification.log','fit-config.json','prereg.sha256','prereg.utc','fit.log','fit-result.json','candidate-freeze.sha256','candidate-freeze.utc','evaluation.log','result.json','visual-camera-receipt.json','run-receipt.json','experiment.ipynb','start.utc',*assets]+[p.name for p in D.glob('*.py')]
for n in sorted(set(files)):shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'elapsed',rec['actualWallElapsedSeconds'])
