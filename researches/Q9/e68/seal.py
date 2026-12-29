from source import *
from datetime import datetime,timezone
import os,shutil
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
for n in ('qualification-lock.sha256','prereg.sha256','candidate-freeze.sha256','dependency-pins.sha256','assay-dependencies.sha256'):check_lock(n)
q=J(D/'qualification.json');c=J(D/'candidate-receipt.json');d=J(D/'independent-native.json');r=J(D/'result.json');b=J(D/'held-render/receipt.json');v=J(D/'official-validation/receipt.json')
assert r['strictPass']and r['passed']==r['total']==7
for key,f in [('actualQualificationSHA256','qualification.json'),('actualPreregSHA256','prereg.sha256'),('actualCandidateFreezeSHA256','candidate-freeze.sha256'),('actualCandidateReceiptSHA256','candidate-receipt.json'),('actualIndependentNativeSHA256','independent-native.json'),('actualOfficialStrictReceiptSHA256','official-validation/receipt.json'),('actualStockCaptureReceiptSHA256','held-render/receipt.json')]:assert r[key]==S(D/f)
for role,p in SOURCE.items():
 assert S(p['path'])==p['sha']==c['roles'][role]['actualSourceSHA256']==b['inputSHA256'][role+'-A']
 assert S(D/'candidates'/f'{role}.glb')==c['roles'][role]['actualCandidateSHA256']==b['inputSHA256'][role+'-B']
 for a in 'AB':assert S(D/'official-validation'/f'{role}-{a}.json')==v['roles'][role][a]['actualOriginalReportSHA256']
 for row in d['roles'][role]['actualPoses']:assert S(D/'private-direct'/f'{role}-{row["actualCase"]["id"]}.npy')==row['actualDirectNativeWorldPrivateSHA256']
assert len(b['actualFrameNPZSHA256'])==28
for f,h in b['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{f}.npz')==h
boards=['actual-ibm-dedup-compact.jpg','actual-ibm-dedup-all.jpg'];U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
end=datetime.now(timezone.utc);start=(D/'start.utc').read_text().strip()
rec={'id':'Q9/e68 actual native exact duplicate inverse-bind buffer view dedup','disposition':'7/7 scoped lossless pass, Willow15.5701933% and Pilot0.2657942% real whole GLB savings, exact all original skin/accessor/ordered JOINTS/binding/source payload IDs/values with view alias and repack only. Same actual native source full direct and stock posed geometry, all14 RGBA pairs exact. Source strict invalid and actual loaded skeleton/matrix capacities unchanged; no default/performance claim.','sourceSHA256':{role:v['sha']for role,v in SOURCE.items()},'candidateSHA256':{role:v['actualCandidateSHA256']for role,v in c['roles'].items()},'qualificationLockSHA256':S(D/'qualification-lock.sha256'),'qualificationSHA256':S(D/'qualification.json'),'preregSHA256':S(D/'prereg.sha256'),'candidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'candidateReceiptSHA256':S(D/'candidate-receipt.json'),'independentNativeSHA256':S(D/'independent-native.json'),'actualStockCaptureSHA256':S(D/'held-render/receipt.json'),'actualOfficialStrictReceiptSHA256':S(D/'official-validation/receipt.json'),'actualFinalResultSHA256':S(D/'result.json'),'actualBoardAssetsSHA256':{f:S(D/f)for f in boards},'actualFirstCompactBoardSHA256':S(D/'actual-ibm-dedup-compact-first.jpg'),'actualPresentationLayoutOnlyPatchSHA256':S(D/'board-layout-only.patch'),'actualSourceCandidateFramesWorldAndOfficialHashesAllVerified':True,'actualFullNativeWorldDirectStates':14,'actualNativeStockRendererFrames':28,'actualAllLoadedBoneNodeBindingsAndFullOriginalIBMRawRowsExact':True,'actualCopyOnWriteCaveat':'Shared original matrix accessor payloads alias exactly; future raw byte editing requires copy-on-write to preserve separate semantics. Source original authoritative unchanged. No measured loaded matrix-memory reduction or skin quota fix.','actualVisualReview':'Personally viewed actual source/B compact real native stock board, source/B exact in paired images. First layout spacing corrected only, both boards preserved, no actual rendering or result change.','startUTC':start,'qualificationUTC':U('qualification.json'),'preregUTC':(D/'prereg.utc').read_text().strip(),'candidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'independentReadUTC':U('independent-native.json'),'officialStrictUTC':U('official-validation/receipt.json'),'captureUTC':U('held-render/receipt.json'),'resultUTC':U('result.json'),'endUTC':end.isoformat(),'actualTotalWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualMeasuredToolWallSeconds':{'exclusiveWrite':{a:v['actualWritingWallSeconds']for a,v in c['roles'].items()},'directNativeAndRawReadback':{a:v['actualWallSeconds']for a,v in d['roles'].items()},'ordinaryActualCapture':b['wallSeconds']}}
dump(D/'run-receipt.json',rec)
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=[
"""from pathlib import Path
import json,hashlib
from IPython.display import Image,display
P=Path('.');J=lambda f:json.loads((P/f).read_text());r=J('result.json');q=J('qualification.json');s=J('run-receipt.json');d=J('independent-native.json')
assert hashlib.sha256((P/'result.json').read_bytes()).hexdigest()==s['actualFinalResultSHA256']
def show(n):
 assert hashlib.sha256((P/n).read_bytes()).hexdigest()==s['actualBoardAssetsSHA256'][n]
 display(Image(filename=str(P/n)))
print(s['disposition'])
print('Actual source metadata qualification:',{a:{k:v for k,v in x.items() if k!='actualOriginalSelectedExclusiveViewRoster'} for a,x in q['roles'].items()})
print('Actual fixed gates:',r['gates'])""",
"""print('Actual native storage and unchanged runtime capacity/strict diagnostics:',r['roles'])
print('Independent original raw payload/metadata/direct pose identities:',{a:{k:v for k,v in x.items() if k!='actualOriginalMatrixAccessorRoster'}for a,x in d['roles'].items()})
show('actual-ibm-dedup-compact.jpg')""",
"""for role,rows in r['actualHeldRows'].items():
 for x in rows:print(role,x['actualCase']['id'],'actual complete raw world exact',x['actualRawFullStockWorldFloat32Exact'],'changed stock RGBA pixels',x['actualRGBAChangedPixels'],'direct vs actual stock max mm',x['actualDirectVsStockWorldMaxMm'])
show('actual-ibm-dedup-all.jpg')
print('Final source-only receipt:',s)"""]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:val=sh.run_cell(code,store_history=False)
 assert val.error_before_exec is None and val.error_in_exec is None
 out=[]
 if cap.stdout:out.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:out.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:out.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=out))
nbf.write(nb,D/'experiment.ipynb');H0=D/'handoff';H0.mkdir(exist_ok=False)
files=['outcome.md','protocol.md','qualify-protocol.md','config.json','registry-check.json','start.utc','qualification-lock.sha256','qualification-lock.utc','qualification.json','qualification.log','source.py','qualify.py','dependency-pins.sha256','prereg.sha256','prereg.utc','compact.py','compact.log','candidate-freeze.sha256','candidate-freeze.utc','candidate-receipt.json','independent.py','independent-native.json','independent.log','viewer.mjs','viewer.bundle.js','render_config.py','capture.py','capture.log','held-render/receipt.json','validate.py','official.log','evaluate.py','evaluation.log','result.json','assay-dependencies.sha256','boards.py','boards-first.py','board-layout-only.patch','actual-ibm-dedup-compact-first.jpg','seal.py','run-receipt.json','experiment.ipynb',*boards]+[str(f.relative_to(D))for f in sorted((D/'official-validation').iterdir())if f.is_file()]
for f in sorted(set(files)):(H0/f).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/f,H0/f)
(H0/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H0)}\n'for p in sorted(H0.rglob('*'))if p.is_file()))
print('manifest',S(H0/'SHA256SUMS'),'files',len((H0/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['actualTotalWallElapsedSeconds'])
