from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).parent;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();J=lambda p:json.load(open(D/p));utc=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
locks=['qualification-prereg.sha256','dense-prelock.sha256','fit-prereg.sha256','candidate-freeze.sha256','eval-prelock.sha256','stock-lock.sha256']
for n in locks:
 for line in (D/n).read_text().splitlines():
  h,f=line.split(maxsplit=1);assert sha(D/f.strip())==h,(n,f)
a=J('qualification.json');c=J('qualification-dense.json');f=J('fit-receipt.json');v=J('evaluation/result.json');s=J('stock.json');w=J('contact-witness.json')
for p,h in a['sourceFiles'].items():assert sha(p)==h
assert v['actualCandidateFreezeSHA256']==sha(D/'candidate-freeze.sha256')
assert s['screenshotSHA256']==sha(D/'stock.png');assert w['resultSHA256']==sha(D/'evaluation/result.json')
assets=['actual-compact-hip.jpg','actual-native-stock.jpg','actual-contact-witness.jpg','stock.png']
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc);
r={'id':'Q9/e25','disposition':'7/10 reject: strong author Mobile native incumbent, no meaningful held improvement, two new exact physical contacts.','actualInputSourceScope':'Actual CC0 Siroino PC + separately authored Mobile from same archive, source-assisted native known pose/rig/full rest correspondence; not independent anatomy or RGB-only reconstruction. Already repaired native source copies exact and originals untouched.','sourceQualification':a,'denseQualification':c,'actualNativeClipCopyReceipt':J('native-clips-receipt.json'),'actualSingleFit':f,'actualEvaluation':v,'actualContactWitness':w,'actualGLTFLoaderReadback':s,'actualOriginalInputSHA256':a['sourceFiles'],'actualFrozenCandidateSHA256':sha(D/'B-native.glb'),'actualEvaluationSHA256':sha(D/'evaluation/result.json'),'actualProtocolAndLockSHA256':{n:sha(D/n)for n in locks},'actualAssetSHA256':{n:sha(D/n)for n in assets},'actualVisualDisposition':'Personally viewed actual source/A/B stock, clay, wire and exact novel same-index triangle witness projections. A/B visually nearly indistinguishable, high source detailed topology distinct, B has new tiny proper contacts; not substantive artistic gain.','startUTC':start,'qualifiedSourceUTC':utc('qualification-dense.json'),'fitPreregUTC':(D/'fit-prereg.utc').read_text().strip(),'candidateFreezeUTC':(D/'candidate-freeze.utc').read_text().strip(),'actualHeldCompleteUTC':utc('evaluation/result.json'),'actualStockCompleteUTC':utc('stock.png'),'endUTC':end.isoformat(),'wallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualMeasuredToolsSeconds':{'singleSolve':f['actualSolveWallSeconds'],'wholeFitAndNativeExport':f['actualFitWallSeconds'],'nativeHeldEvaluation':v['actualEvalWallSeconds'],'actualStockCapture':s['wallSeconds']},'timingScope':'Measured tool time only where instrumented. PHX CPU, existing Node/Three r179 and Python. Actual wall includes study qualification, authoring, fixed candidate, native held physical renders, review and packaging; no re-run for timing.'}
(D/'run-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import display,Image\nP=Path('.');r=json.load(open(P/'run-receipt.json'))\ndef asset(n):\n assert hashlib.sha256((P/n).read_bytes()).hexdigest()==r['actualAssetSHA256'][n];display(Image(filename=str(P/n)))\nprint(r['actualInputSourceScope']);print(r['disposition']);print('Rest qualification', {k:v for k,v in r['sourceQualification'].items() if k!='rows'});print('Dense qualification',{k:v for k,v in r['denseQualification'].items() if k!='rows'});print('Actual source clip copy',r['actualNativeClipCopyReceipt'])",
"f=r['actualSingleFit'];print('Rank, cond',f['actualDataRank'],f['actualDataCondition']);print('Actual train initial/final RMS',f['actualInitialObjectiveRMSMm'],f['actualFinalPredictedDataRMSMm']);print('Fit receipt',f['actualNativeExport']);print('Actual held metrics',r['actualEvaluation']['aggregate']);print('All locked gates',r['actualEvaluation']['gates']);asset('actual-compact-hip.jpg')",
"print('Actual source topology and native standard clip readback',r['actualGLTFLoaderReadback']['roster']);print('Actual state strict pair and local shape:', [(s,[(k,x['actualFullStrictPairs'],x.get('actualTrueTargetToSourceLocalRMSmm')) for k,x in v.items()]) for s,v in r['actualEvaluation']['states'].items()]);asset('actual-native-stock.jpg')",
"print(r['actualContactWitness']);asset('actual-contact-witness.jpg');print(r['actualVisualDisposition']);print('Actual wall minutes',r['wallElapsedSeconds']/60,'instrumented tools seconds',r['actualMeasuredToolsSeconds'])"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None,(i,z.error_before_exec,z.error_in_exec)
 out=[]
 if cap.stdout:out.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:out.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:out.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=out))
nbf.write(nb,D/'experiment.ipynb')
H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','protocol.md','clips.json','evaluator-scope.md','start.utc','fit-prereg.utc','candidate-freeze.utc',*locks,'qualification.json','qualification-dense.json','native-clips-receipt.json','fit-receipt.json','evaluation/result.json','contact-witness.json','stock-config.json','stock.json','run-receipt.json','experiment.ipynb',*assets]
files+=[p.name for p in D.glob('*.py')]+['viewer.mjs']+[p.name for p in D.glob('*.log')if not p.name.endswith('.chrome.log')]
for n in sorted(set(files)):
 p=H/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(D/n,p)
(H/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',sha(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',sha(D/'experiment.ipynb'),'receipt',sha(D/'run-receipt.json'),'wall seconds',r['wallElapsedSeconds'])
