from pathlib import Path
import hashlib,json,shutil,os
from datetime import datetime,timezone
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();J=lambda p:json.load(open(D/p));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
for line in (D/'prereg.sha256').read_text().splitlines():
 h,p=line.split(maxsplit=1);assert S(D/p.strip())==h
q=J('qualification.json');c=J('candidate-receipt.json');g=J('geometry-result.json');b=J('held-render/receipt.json');r=J('result.json')
for k,p in [('actualPreregSHA256','prereg.sha256'),('actualQualificationSHA256','qualification.json'),('actualCandidateSHA256Receipt','candidate-receipt.json'),('actualGeometryResultSHA256','geometry-result.json'),('actualConsumerCaptureSHA256','held-render/receipt.json')]:assert r[k]==S(D/p)
assert r['passed']==4 and r['total']==7 and not r['strictPass']
from source import SRC,EXPECT
assert S(SRC)==EXPECT==q['sourceSHA256']==c['actualSourceSHA256']
for a,z in c['arms'].items():assert S(D/'candidates'/f'{a}.glb')==z['actualCandidateSHA256']==b['inputSHA256'][a]
for n,s in g['actualPrivateWitnessFileSHA256'].items():assert S(D/'private-geometry'/n)==s
for n,s in b['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{n}.npz')==s
assets=['actual-boot-lod-compact.jpg','actual-boot-lod-all.jpg','actual-boot-lod-wire.jpg','actual-boot-lod-metrics.png'];start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
rec={'id':'Q9/e37 actual paired hollow boot-wall triangle budget','disposition':'4/7 strict reject. Both actual boot walls reduce to2600T/shell, true native closure/states exact retained, actual silhouette ~.9934, B no collapse/self/cross-boot but worse held source shape/gap and 1744 new original fixed-context-face occurrences. No promotion.','actualSourceSHA256':EXPECT,'actualCandidateSHA256':{a:z['actualCandidateSHA256']for a,z in c['arms'].items()},'actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualGeometryReceiptSHA256':S(D/'geometry-result.json'),'actualNativeConsumerReceiptSHA256':S(D/'held-render/receipt.json'),'actualResultSHA256':S(D/'result.json'),'actualAssetsSHA256':{n:S(D/n)for n in assets},'actualSourceCodeTree':'bcd1fc2c5b9d6e952a51315e8abe216a0576c76b','actualOrdinaryBundleSHA256':S(D/'viewer.bundle.js'),'actualIndependentBundleRebuildExact':S(D/'viewer.bundle.js')==S('${ANIMAKE_REBUILT_BOOT_LOD_BUNDLE}'),'actualAuthorVisualScope':'Actual ordinary source/A/B lower-leg view and actual native source/candidate wire personally inspected. Visible silhouette remains near-identical despite local source budget reduction; physical original-context new contacts and poorer native gap/shape mean not accepted. Source known actual role only.','startUTC':start,'actualQualificationUTC':U('qualification.json'),'preregUTC':(D/'prereg.utc').read_text().strip(),'actualCandidateUTC':U('candidate-receipt.json'),'actualGeometryUTC':U('geometry-result.json'),'actualNativeConsumerUTC':U('held-render/receipt.json'),'actualResultUTC':U('result.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualToolSeconds':{'actualBuild':{a:z['actualBuildSeconds']for a,z in c['arms'].items()},'actualIndependentGeometryContact':sum(z['actualGeometryEvaluationSeconds']for z in g['actualCases']),'actualNativeConsumerCapture':b['wallSeconds']},'scope':'Actual native known source paired wall LOD. Exact private source and candidate binary evidence, actual private original context face/mesh witnesses and raw display arrays retained. Geometry scope two original boot uppers only, no default role change, no synthesis or retune; source-only code and actual readback/diagnostic images.'}
assert rec['actualIndependentBundleRebuildExact']
(D/'run-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import display,Image\nP=Path('.');r=json.load(open(P/'run-receipt.json'));e=json.load(open(P/'result.json'));g=json.load(open(P/'geometry-result.json'));q=json.load(open(P/'qualification.json'));c=json.load(open(P/'candidate-receipt.json'))\nassert hashlib.sha256((P/'result.json').read_bytes()).hexdigest()==r['actualResultSHA256']\ndef show(name):\n assert hashlib.sha256((P/name).read_bytes()).hexdigest()==r['actualAssetsSHA256'][name];display(Image(filename=str(P/name)))\nprint(r['disposition']);print('Actual source qualification',q);print('Actual immutable candidates',r['actualCandidateSHA256']);print('Actual chosen native station rosters',[(a,[(s,v['actualOriginalRowsSelected'],v['actualOriginalColsSelected'])for s,v in x['actualNativeBoots'].items()])for a,x in c['arms'].items()]);print('Locked gates',e['gates'])",
"print('Actual independent held source correspondence P95 mm',g['actualHeldPooledP95MM']);print('Actual source/outside retained exact',g['actualExactSourceReadback']);print('Actual native pose fixed context stable original face identity counts',[(x['actualCase']['id'],x['actualCrossBootPairs'],[(s,v['actualReferenceNativeContextStrictPairOccurrences'],[(a,z['actualNewOriginalContextFaceIDs'],z['actualSourceRelativeStrictSelfCount'],z['actualNewContextOriginalFacePartCounts'])for a,z in v['arms'].items()])for s,v in x['sides'].items()])for x in g['actualCases']]);show('actual-boot-lod-metrics.png');show('actual-boot-lod-wire.jpg')",
"print('Actual ordinary native role counts',e['actualOrdinaryConsumerRoles']);print('Actual fixed held image metrics',e['actualImageCases']);show('actual-boot-lod-compact.jpg')",
"print('Actual source and candidate process wall',r['actualWallElapsedSeconds'],r['actualToolSeconds']);print(r['actualAuthorVisualScope']);show('actual-boot-lod-all.jpg')"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as c:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None,(i,z.error_before_exec,z.error_in_exec)
 out=[]
 if c.stdout:out.append(nbf.v4.new_output('stream',name='stdout',text=c.stdout))
 if c.stderr:out.append(nbf.v4.new_output('stream',name='stderr',text=c.stderr))
 for o in c.outputs:out.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=out))
nbf.write(nb,D/'experiment.ipynb');H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','protocol.md','registry-check.json','qualification.json','source-rest-check.json','candidate-receipt.json','geometry-result.json','held-render/receipt.json','result.json','run-receipt.json','config.json','experiment.ipynb','prereg.sha256','prereg.utc','start.utc','qualification.log','build.log','geometry.log','capture.log','evaluation.log','viewer.mjs',*assets]+[p.name for p in D.glob('*.py')]
for n in sorted(set(files)):
 (H/n).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['actualWallElapsedSeconds'])
