from pathlib import Path
import json,shutil,os,hashlib
from datetime import datetime,timezone
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from glb import SOURCE,S
D=Path(__file__).parent;J=lambda p:json.load(open(D/p));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
for f in ['prereg.sha256','candidate-freeze.sha256']:
 for line in (D/f).read_text().splitlines():
    h,p=line.split(maxsplit=1);assert S(D/p)==h
r=J('result.json');g=J('geometry-result.json');c=J('candidate-receipt.json');b=J('held-render/receipt.json')
assert r['passed']==5 and r['total']==8 and not r['strictPass']
for k,p in [('actualPreregSHA256','prereg.sha256'),('actualQualificationSHA256','qualification.json'),('actualCandidateReceiptSHA256','candidate-receipt.json'),('actualGeometryResultSHA256','geometry-result.json'),('actualConsumerReceiptSHA256','held-render/receipt.json')]:assert r[k]==S(D/p)
for role,s in SOURCE.items():
 assert S(s['path'])==s['sha256']==b['inputSHA256'][role+'-Source']
 for a,v in c['roles'][role].items():assert S(D/'candidates'/f'{role}-{a}.glb')==v['actualCandidateSHA256']==b['inputSHA256'][role+'-'+a]
for n,h in g['actualPrivateWitnessFileSHA256'].items():assert S(D/'private-geometry'/n)==h
assert len(b['actualFrameNPZSHA256'])==24
for n,h in b['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{n}.npz')==h
assets=['actual-key-budget-compact.jpg','actual-key-budget-all.jpg','actual-key-budget-metrics.png']
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
receipt={'id':'Q9/e39 actual matched native animation key-budget selection','disposition':'5/8 strict reject. Actual Willow strong fidelity gain vs uniform, Pilot world P95 and absolute velocity fail; both B introduce exact new sampled source-state strict contact pairs. True selected raw key bytes half, whole file savings modest. Native ordinary render scope qualified. No default.','sourceSHA256':{k:v['sha256']for k,v in SOURCE.items()},'candidateSHA256':{k:{a:z['actualCandidateSHA256']for a,z in v.items()}for k,v in c['roles'].items()},'preregSHA256':S(D/'prereg.sha256'),'candidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'qualificationSHA256':S(D/'qualification.json'),'resultSHA256':S(D/'result.json'),'actualGeometryReceiptSHA256':S(D/'geometry-result.json'),'actualOrdinaryReceiptSHA256':S(D/'held-render/receipt.json'),'actualAssetsSHA256':{n:S(D/n)for n in assets},'actualOriginalEvaluatorSHA256':S(D/'evaluate.py'),'actualReaderOnlyAdapterSHA256':S(D/'evaluate-readback.py'),'actualReaderOnlyPatchSHA256':S(D/'evaluator-receipt-key-only.patch'),'actualAdapterUTC':(D/'evaluator-adapter.utc').read_text().strip(),'actualOneToOneCaseIDs':len(set(b['actualFrameNPZSHA256'])&{x['id']for x in b['records']})==24,'actualBoardFontOnlyPatchSHA256':S(D/'board-font-only.patch'),'actualIndependentBundleRebuildExact':S(D/'viewer.bundle.js')==S('${ANIMAKE_REBUILT_KEY_BUDGET_BUNDLE}'),'actualBundleSHA256':S(D/'viewer.bundle.js'),'startUTC':start,'actualQualificationUTC':U('qualification.json'),'preLockUTC':(D/'prereg.utc').read_text().strip(),'actualCandidatesFrozenUTC':U('candidate-freeze.sha256'),'actualGeometryCompleteUTC':U('geometry-result.json'),'actualOrdinaryCompleteUTC':U('held-render/receipt.json'),'actualFirstScoreUTC':U('result.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualToolSeconds':{'selectionAndNativeWrite':{k:{a:z['actualBuildSeconds']for a,z in v.items()}for k,v in c['roles'].items()},'independentGeometryAndContacts':sum(x['evaluationSeconds']for y in g['roles'].values()for x in y['actualHeldRows']),'ordinaryNativeCapture':b['wallSeconds']},'actualAuthorVisualScope':'Personally inspected actual stock compact comparison and held native error chart. Same-time view differences small, Willow A actual pixel displacement more obvious at first displayed turning frame; B visually near original. Both role source inherited and new physical contacts prevent promotion. No general art or whole-animation clearance claim.'}
assert receipt['actualIndependentBundleRebuildExact']and receipt['actualOneToOneCaseIDs']
(D/'run-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import Image,display\nP=Path('.');r=json.load(open(P/'run-receipt.json'));e=json.load(open(P/'result.json'));g=json.load(open(P/'geometry-result.json'));q=json.load(open(P/'qualification.json'));c=json.load(open(P/'candidate-receipt.json'))\nassert hashlib.sha256((P/'result.json').read_bytes()).hexdigest()==r['resultSHA256']\ndef show(n):\n assert hashlib.sha256((P/n).read_bytes()).hexdigest()==r['actualAssetsSHA256'][n];display(Image(filename=str(P/n)))\nprint(r['disposition']);print('Actual source/native candidate SHA',r['sourceSHA256'],r['candidateSHA256']);print('Actual registered original key counts',[(k,v['eligibleChannels'],v['originalKeysPerEligibleChannel'],v['fixedRetainedKeysPerEligibleChannel'])for k,v in q['roles'].items()]);print('Actual locked gates',e['gates'])",
"for k,v in e['roles'].items():\n print(k,'native key payload ratios',v['actualSelectedKeyPayloadRatios'],'whole file bytes',v['actualTotalFileBytes']);print('Held whole-world, velocity, semantic regions',v['heldGeometry']);print('Worst per-part P95 regression',v['perPartWorstP95RegressionMm']);print('Peak',v['peakActualLocalNativePartMm']);print('Exact raw readback',g['roles'][k]['actualIndependentRawReadback']);print('All exact source-state contact rows',[(x['heldIndex'],x['contacts'])for x in g['roles'][k]['actualHeldRows'] if x['contacts']])\nshow('actual-key-budget-metrics.png')",
"print('Actual fixed ordinary image and independent native world readback',e['actualHeldImages']);show('actual-key-budget-compact.jpg')",
"print('Actual timings and hashes',r);show('actual-key-budget-all.jpg')"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as ca:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None,(i,z.error_before_exec,z.error_in_exec)
 out=[]
 if ca.stdout:out.append(nbf.v4.new_output('stream',name='stdout',text=ca.stdout))
 if ca.stderr:out.append(nbf.v4.new_output('stream',name='stderr',text=ca.stderr))
 for o in ca.outputs:out.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=out))
nbf.write(nb,D/'experiment.ipynb');H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','protocol.md','registry-check.json','qualification.json','candidate-receipt.json','candidate-freeze.sha256','geometry-result.json','held-render/receipt.json','result.json','run-receipt.json','config.json','render-config.json','prereg.sha256','prereg.utc','dependency-pins.sha256','start.utc','qualification.log','build.log','geometry.log','capture.log','evaluation.log','viewer.mjs','viewer.bundle.js','bundle-rebuild.log','evaluator-adapter.utc','evaluator-receipt-key-only.patch','board-font-only.patch','experiment.ipynb',*assets]+[p.name for p in D.glob('*.py')]
for n in sorted(set(files)):
 (H/n).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',receipt['actualWallElapsedSeconds'])
