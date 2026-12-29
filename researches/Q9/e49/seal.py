from source import *
import os,shutil
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from datetime import datetime,timezone
J=lambda f:json.load(open(D/f))
q=J('qualification.json');r=J('independent-rays.json');assert q['actualQualificationLockSHA256']==S(D/'qualification-lock.sha256')and r['actualQualificationSHA256']==S(D/'qualification.json')
assert q['actualSourceQualificationPass']is False and q['actualMatchedRemovalCountFromLockedRule']==210 and S(SRC)==SH
assert r['actualMatchedWitnessCount']==24 and all(x['actualMatch']for x in r['actualRows'])
for line in (D/'qualification-lock.sha256').read_text().splitlines():
 h,p=line.split(maxsplit=1);assert S(D/p)==h
O=D/'private-source-qualification';assert S(O/'source-qualification.npz')==q['actualSourcePrivateQualificationSHA256']
for rec in q['actualSourceDevelopment']:
 for f,h in rec['actualPrivateWitnessFiles'].items():assert S(O/rec['actualSourceDevPose']['id']/f)==h
assert len({r['actualBodyPosePHash']for r in q['actualSourceDevelopment']})==4
assert len(list(O.iterdir()))==5 and not (D/'candidate').exists()and not (D/'held').exists()
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc);w=q['actualMatchedRemovalCountFromLockedRule']
out={'id':'Q9/e49 reversible outfit-specific hidden face display-index prior qualification','disposition':'STOP source-only, 210 matched eligible vs prospective 500 minimum. No candidate/held execution, no native geometry edit or model acceptance.','actualSourceSHA256':SH,'actualQualificationLockSHA256':S(D/'qualification-lock.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualIndependentRayWitnessSHA256':S(D/'independent-rays.json'),'actualOriginalBeforeExecAdapterDiffSHA256':S(D/'source-adapter-before-exec.patch'),'actualAssetSHA256':S(D/'actual-source-coverage.jpg'),'actualQualifiedMatchedCount':w,'actualSelectedBodyFraction':w/q['actualOriginalBodyT'],'actualOriginalCompleteRoleFraction':w/q['actualSourceT'],'actualNativePosesDistinctConfirmed':4,'actualNoCandidateOrHeldExecuted':True,'actualNoSourceMutation':True,'actualAuthorVisualScope':'Personally inspected native source x-ray eligibility figure. It shows actual original source projected triangle regions, not a native edited output or full stock art view.','startUTC':start,'qualificationLockUTC':(D/'qualification-lock.utc').read_text().strip(),'qualificationResultUTC':datetime.fromtimestamp((D/'qualification.json').stat().st_mtime,timezone.utc).isoformat(),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualMeasuredQualificationRayWallSeconds':sum(v['actualQualificationWallSeconds']for v in q['actualSourceDevelopment']),'actualSampleRays':sum(int(v['actualSampleRayQueryLog'].split()[5].rstrip(','))for v in q['actualSourceDevelopment']),'actualCxxBinarySHA256':S(D/'qualify')}
(D/'run-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import Image,display\np=Path('.');J=lambda f:json.load(open(p/f));q=J('qualification.json');r=J('run-receipt.json');w=J('independent-rays.json')\nassert hashlib.sha256((p/'qualification.json').read_bytes()).hexdigest()==r['actualQualificationSHA256']\nprint(r['disposition']);print('Original source',q['actualOriginalBodyT'],q['actualOriginalBodyRawV'],q['actualOriginalWeldedEdgeIncidence']);print('Actual opaque source garment component roster',q['actualActualNamedGarment']);print('Actual fixed scope',J('qualify-config.json'));print('Actual qualification evidence',q)", "print('Actual independent witness result',w);print('Final source-only receipt',r)\nassert hashlib.sha256((p/'actual-source-coverage.jpg').read_bytes()).hexdigest()==r['actualAssetSHA256'];display(Image(filename='actual-source-coverage.jpg'))"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None
 o=[]
 if cap.stdout:o.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:o.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for d in cap.outputs:o.append(nbf.v4.new_output('display_data',data=d.data,metadata=d.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=o))
nbf.write(nb,D/'experiment.ipynb')
H=D/'handoff';assert not H.exists();H.mkdir();files=['outcome.md','qualification-lock.sha256','qualification-lock.utc','qualification-init.sha256','qualification-init.utc','qualification.json','qualification.log','qualify-config.json','qualify.cpp','source-adapter-before-exec.patch','initial-before-source-exec/source.py','initial-before-source-exec/qualification-init.sha256','initial-before-source-exec/qualification-init.utc','independent-rays.json','actual-source-coverage.jpg','run-receipt.json','experiment.ipynb','start.utc']+[f.name for f in D.glob('*.py')]
for f in sorted(set(files)):(H/f).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/f,H/f)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'))
