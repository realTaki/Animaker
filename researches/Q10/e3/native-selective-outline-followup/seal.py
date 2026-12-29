from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();J=lambda p:json.load(open(D/p));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
locks=['source-qual-lock.sha256','gbuffer-qualification-code-lock.sha256','held-prereg.sha256']
for n in locks:
 for l in (D/n).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p.strip())==h,(n,p)
q=J('source-qualification.json');r=J('evaluation/result.json');a=J('held-render/receipt.json');g=J('gbuffer-qualification.json');p=J('helper-parity.json');m=J('motion-readback.json')
assert r['actualPreregSHA256']==S(D/'held-prereg.sha256') and r['actualHeldCaptureSHA256']==S(D/'held-render/receipt.json') and r['actualQualifiedRestSHA256']==S(D/'gbuffer-qualification.json')
for k,v in q['roles'].items():
 assert S(v['path'])==v['sha256']==a['inputSHA256'][k]
for directory in ['qualify-render','held-render']:
 for k,h in J(directory+'/receipt.json')['actualFrameNPZSHA256'].items():assert S(D/directory/(k+'.npz'))==h
assert len(r['results'])==19 and r['strictPass'] and r['passed']==9
assert p['actualExactCases']==19 and p['actualFrozenResultSHA256']==S(D/'evaluation/result.json') and p['actualHelperSHA256']==S(D/'selective_outline.py')
assert m['actualHeldReceiptSHA256']==S(D/'held-render/receipt.json')
assets=['actual-native-outline-board.jpg','actual-compact-outline.jpg','actual-outline-metrics.png']
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
rec={'id':'Q10/e3 native selective outline continuation','disposition':'9/9 actual preregistered technical line gates. Pooled false-ink count down58.88%, optical/mouth-zone down99.10%, visible optics/mouth overlap down63.34%, actual supported strong depth/exterior recall both unchanged100%; temporal stable 0→0. Independent human art not measured.','actualSourceIdentities':{k:v['sha256']for k,v in q['roles'].items()},'actualNativeSourceScope':{k:{'actualNativePrimitiveRows':v['actualNativePrimitiveRows'],'actualAllAlphaOpaque':v['allActualAlphaOpaque'],'actualHeadSkinHeightM':v['actualHeadSkinHeightM'],'actualMouthOwner':v['nativePilotMouthIndependentOwner']}for k,v in q['roles'].items()},'actualAllLockSHA256':{n:S(D/n)for n in locks},'actualAssetSHA256':{n:S(D/n)for n in assets},'actualResultSHA256':S(D/'evaluation/result.json'),'actualRestRayQualificationSHA256':S(D/'gbuffer-qualification.json'),'actualHeldReceiptSHA256':S(D/'held-render/receipt.json'),'actualReusableHelperSHA256':S(D/'selective_outline.py'),'actualExactHelperParitySHA256':S(D/'helper-parity.json'),'actualMotionReadbackSHA256':S(D/'motion-readback.json'),'actualBuildRecipe':'node_modules/.bin/esbuild gbuffer-viewer.mjs --bundle --format=iife --outfile=gbuffer.bundle.js','actualLockedBundleSHA256':S(D/'gbuffer.bundle.js'),'actualIndependentBundleRebuildExact':S('${ANIMAKE_EPHEMERAL_REPLAY_BUNDLE}')==S(D/'gbuffer.bundle.js'),'actualToolVersions':{'node':'22.22.1','three':'0.179.1','esbuild':'0.28.2','python':'3.14.4'},'actualVisualDisposition':'Personally viewed actual full six-row ordinary native/A/B/owner board, compact comparison and chart. B visibly avoids some dotted crown lines, Willow black spot-mouth and heavy lip perimeter. Dark Pilot hair difference subtler; source poses and some black geometry edge ink/eyelid marks remain. Geometry proxy does not tell desired art stroke set. No model art acceptance.','startUTC':start,'qualificationUTC':U('gbuffer-qualification.json'),'preregUTC':(D/'prereg.utc').read_text().strip(),'actualCaptureEndUTC':U('held-render/receipt.json'),'actualEvaluationEndUTC':U('evaluation/result.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualMeasuredCaptureSeconds':{'restQualification':J('qualify-render/receipt.json')['wallSeconds'],'held':a['wallSeconds']},'scope':'Actual source safe only. No role or mesh changes, no external rendering/model service. Raw native role GLBs, private actual Gbuffer and fine-mask arrays retained at original test path; no third party source mesh; generated dependency bundle reproducible but omitted. Input source qualification and actual captured data before scored hold; no tune or alternate condition. Only B operator extracted after scoring and exactly replayed on frozen masks; no new held evaluation.'}
assert rec['actualIndependentBundleRebuildExact']
(D/'run-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import display,Image\nP=Path('.');r=json.load(open(P/'run-receipt.json'));e=json.load(open(P/'evaluation/result.json'));q=json.load(open(P/'gbuffer-qualification.json'))\nassert hashlib.sha256((P/'evaluation/result.json').read_bytes()).hexdigest()==r['actualResultSHA256']\ndef show(n):\n assert hashlib.sha256((P/n).read_bytes()).hexdigest()==r['actualAssetSHA256'][n];display(Image(filename=str(P/n)))\nprint(r['disposition']);print('Actual native source identity and scope',r['actualSourceIdentities'],r['actualNativeSourceScope']);print('Independent actual rest ray qualification',[(k,v['actualNativeRaySamples'],v['actualQualifiedRaySamples'],v['actualNativeMaxDepthErrorMm'],v['actualNativeMinNormalDot'])for k,v in q['actualRoles'].items()]);print('Prelock',e['actualPreregSHA256'])",
"print('Actual preregistered gate results:',e['gates']);print('Actual pooled metrics:',e['aggregate']);print('Actual per-role metrics:',e['roles']);show('actual-outline-metrics.png')",
"print('Actual motion support, clip times and changed pixels:',json.load(open(P/'motion-readback.json'))['pairs']);print('Actual temporal gate values:',e['qualifiedTemporalBlinkPairs']);print('All actual19 case guards:',[(x['id'],x['actualGBufferGuard'])for x in e['results']]);show('actual-compact-outline.jpg')",
"j=json.load(open(P/'helper-parity.json'));print('Actual exact optional helper masks:',j['actualExactCases'],'All XOR:',[x['exactFrozenBMaskXOR']for x in j['actualCases']]);print('Native held+qualification capture seconds',r['actualMeasuredCaptureSeconds'],'actual total wall elapsed',r['actualWallElapsedSeconds']);print(r['actualVisualDisposition']);show('actual-native-outline-board.jpg')"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True) as c:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None,(i,z.error_before_exec,z.error_in_exec)
 out=[]
 if c.stdout:out.append(nbf.v4.new_output('stream',name='stdout',text=c.stdout))
 if c.stderr:out.append(nbf.v4.new_output('stream',name='stderr',text=c.stderr))
 for o in c.outputs:out.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=out))
nbf.write(nb,D/'experiment.ipynb');H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','protocol.md','config-qual.json','config-held.json','source-qualification.json','gbuffer-qualification.json','qualify-render/receipt.json','held-render/receipt.json','evaluation/result.json','helper-parity.json','motion-readback.json','run-receipt.json','experiment.ipynb','start.utc','prereg.utc',*locks,*assets,'gbuffer-viewer.mjs','qualify-capture.log','held-capture.log','score.log']+[p.name for p in D.glob('*.py')]
for n in sorted(set(files)):
 (H/n).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['actualWallElapsedSeconds'])
