from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();J=lambda p:json.load(open(D/p));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
locks=['qualification-lock.sha256','proposed-lock.sha256','full-prereg.sha256','evaluation-report-code.sha256']
for n in locks:
 for l in (D/n).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p.strip())==h,(n,p)
q=J('qualification.json');r=J('result.json');a=J('actual-board.json')
assert r['actualPreregSHA256']==S(D/'full-prereg.sha256')and r['actualBoardSHA256']==S(D/'actual-board.png') and r['actualRendererReceiptSHA256']==S(D/'actual-board.json')
for k,v in q['sources'].items():assert S(v['path'])==v['sha256']==a['inputSHA256'][k]
assert r['actualSafetyPass']and r['actualSafetyPassed']==6
assets=['actual-board.png','actual-compact-bounds-board.jpg','actual-compact-witness.jpg','actual-runtime-timing.png']
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
rec={'id':'Q9/e4 ordinary animated native bounds continuation','disposition':'6/6 actual technical safety. C/D B-identical every14 actual frame, actual geometry/posed world positions invariant. D update much faster than C, useful total improvement on Willow only; Pilot no-cull simpler.','actualSourceMetadata':q,'actualEvaluation':r,'actualRendererReceiptSHA256':S(D/'actual-board.json'),'actualReusableHelperSHA256':S(D/'animated-bounds.mjs'),'actualRecipeSHA256':S(D/'METHOD.md'),'actualImmutableSourceSHA256':{k:v['sha256']for k,v in q['sources'].items()},'actualAllLockSHA256':{n:S(D/n)for n in locks},'actualAssetSHA256':{n:S(D/n)for n in assets},'actualVisualDisposition':'Personally saw actual A/B/C/D compact and full source-derived screenshots; two late Willow root-travel frames vanish A, B/C/D identical visible geometry; genuine blink and smile rendered with D fallback. Pilot unchanged. Actual timing chart visually verified, title distinguishes invalid A. Not art acceptance.','actualVisualFormattingOnly':'Timing initially generated same numerical data then chart title clarified A invalid Willow; no metric/candidate/renderer score changes. Actual full screenshot remains original exact.', 'startUTC':start,'qualificationUTC':U('qualification.json'),'preregUTC':(D/'prereg.utc').read_text().strip(),'actualCaptureCompleteUTC':U('actual-board.json'),'actualEvaluationCompleteUTC':U('result.json'),'endUTC':end.isoformat(),'wallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualMeasuredToolsSeconds':{'actualBrowserCaptureAllQualityAndTiming':a['wallSeconds']},'scope':'Actual PHX CPU browser and local existing pinned Three r179, exact asset identity, no mesh/rig/morph output created. Actual source 14 case quality+2 fixed warm repeats; helper not default adopted. No synthetic fixture, test active morph fallback actual. Native geometry editing invalidation implemented as explicit guard but not induced on these immutable sources.'}
(D/'run-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import display,Image\nP=Path('.');r=json.load(open(P/'run-receipt.json'))\ndef asset(n):\n assert hashlib.sha256((P/n).read_bytes()).hexdigest()==r['actualAssetSHA256'][n];display(Image(filename=str(P/n)))\nprint(r['disposition']);print('Actual source identities',r['actualImmutableSourceSHA256']);print('Official pinned Three source',r['actualSourceMetadata']['pinnedThreeSourceSHA256']);print('Source role metadata actual',[(k,v['actualSkinnedPrimitiveRows'],v['actualPhysicalRenderVertices'],v['actualIndexedTriangles'],v['actualWeightedBoneBoxes'],v['actualRawWeightSumMinMax'])for k,v in r['actualSourceMetadata']['sources'].items()]);print('Helper SHA',r['actualReusableHelperSHA256'])",
"e=r['actualEvaluation'];print('Actual safety',e['safety']);print('Per actual role/arm quality',[(k,[(a,v['quality'])for a,v in s['arms'].items()])for k,s in e['roles'].items()]);asset('actual-compact-witness.jpg')",
"print('Actual warm matched runtime medians',[(k,[(a,v['timing'])for a,v in s['arms'].items()])for k,s in e['roles'].items()]);print('Observed D benefit/prepare crossover',[(k,s['actualDVsCMedianBoundUpdateSpeedup'],s['actualMedianDTotalRelativeToB'],s['actualApproxWarmCrossoverFramesDVsB'])for k,s in e['roles'].items()]);asset('actual-runtime-timing.png')",
"asset('actual-compact-bounds-board.jpg');asset('actual-board.png');print(r['actualVisualDisposition']);print('Actual wall seconds',r['wallElapsedSeconds'],'actual capture wall seconds',r['actualMeasuredToolsSeconds'])"]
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
files=['outcome.md','METHOD.md','protocol.md','config.json','qualification.json','result.json','actual-board.json','run-receipt.json','experiment.ipynb','start.utc','prereg.utc',*locks,*assets]
files+=[p.name for p in D.glob('*.py')]+['animated-bounds.mjs','viewer.mjs','capture.log']
for n in sorted(set(files)):shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['wallElapsedSeconds'])
