from source import *
import os,shutil
from datetime import datetime,timezone
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
J=lambda f:json.load(open(D/f));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
for line in (D/'qualification-lock.sha256').read_text().splitlines():
 h,p=line.split(maxsplit=1);assert S(D/p)==h
q=J('qualification.json');z=J('joint-diagnosis.json')
assert not q['actualSourceQualificationPass']and q['actualDistinctDifferingGroupsAboveFixed0p5Mm']==0 and q['actualOverallLargestNativeSourceActualGapMm']<.001
assert S(SRC)==SH and z['actualSourceQualificationSHA256']==S(D/'qualification.json') and z['actualMaxIndependentNativePRecomputeDiffMm']<1e-5
assert not any((D/f).exists()for f in ['candidate','held','private-held','candidate-freeze.sha256'])
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
r={'id':'Q9/e55 native weld identity source qualification','disposition':'STOP no A/B or held: actual 16 distinct effective W source groups at same exact rest P do not meaningfully separate in locked dev poses; max .00015867mm, 0/16 >=.5mm. No general weld-safety or author intent claim.','actualOriginalSourceSHA256':SH,'actualQualificationLockSHA256':S(D/'qualification-lock.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualJointDiagnosisSHA256':S(D/'joint-diagnosis.json'),'actualDiagnosticReportingNameRepairPatchSHA256':S(D/'diagnostic-name-only.patch'),'actualVisibleSourceFigureSHA256':S(D/'actual-weld-source-stop.jpg'),'actualDiagnosticOnlyNoNewSourcePoses':True,'actualNoCandidateOrHeld':True,'startUTC':start,'actualPreQualificationLockUTC':(D/'qualification-lock.utc').read_text().strip(),'actualQualificationResultUTC':U('qualification.json'),'actualJointDiagnosisUTC':U('joint-diagnosis.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualAuthorVisualScope':'Personally inspected actual original coat source x-ray projected faces and source gap chart. No alternate weld/edited geometry or stock appearance claim.'}
(D/'run-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import Image,display\np=Path('.');J=lambda f:json.load(open(p/f));q=J('qualification.json');r=J('run-receipt.json');z=J('joint-diagnosis.json')\nassert hashlib.sha256((p/'qualification.json').read_bytes()).hexdigest()==r['actualQualificationSHA256']\nprint(r['disposition']);print('Actual original source and prospective qualification scope',J('qualification-config.json'));print('All actual source qualifying observations',q)","print('Actual independent known-dev native weight/joint arithmetic',z);assert hashlib.sha256((p/'actual-weld-source-stop.jpg').read_bytes()).hexdigest()==r['actualVisibleSourceFigureSHA256'];display(Image(filename='actual-weld-source-stop.jpg'));print(r)"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:a=sh.run_cell(code,store_history=False)
 assert a.error_before_exec is None and a.error_in_exec is None
 outs=[]
 if cap.stdout:outs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:outs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for d in cap.outputs:outs.append(nbf.v4.new_output('display_data',data=d.data,metadata=d.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=outs))
nbf.write(nb,D/'experiment.ipynb')
H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','registry-check.json','qualification-config.json','qualification-lock.sha256','qualification-lock.utc','qualification.json','qualification.log','joint-diagnosis.json','diagnostic.log','diagnostic-name-only.patch','actual-weld-source-stop.jpg','run-receipt.json','experiment.ipynb','start.utc']+[p.name for p in D.glob('*.py')]
for n in sorted(set(files)):shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'notebook',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'))
