from pathlib import Path
import hashlib,json,shutil,os
from datetime import datetime,timezone
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();J=lambda p:json.load(open(D/p));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
for line in (D/'prereg.sha256').read_text().splitlines():
 h,p=line.split(maxsplit=1);assert S(D/p.strip())==h
q=J('qualification.json');c=J('candidate-receipt.json');n=J('independent-native-readback.json');v=J('official-validation/receipt.json');b=J('held-render/receipt.json');r=J('result.json')
assert all(r[k]==S(D/p)for k,p in [('actualPreregSHA256','prereg.sha256'),('actualQualificationSHA256','qualification.json'),('actualCandidateReceiptSHA256','candidate-receipt.json'),('actualIndependentNativeSHA256','independent-native-readback.json'),('actualOfficialStrictReceiptSHA256','official-validation/receipt.json'),('actualHeldConsumerReceiptSHA256','held-render/receipt.json')])
assert r['passed']==r['total']==7 and r['strictPass']
from glb import SOURCE
for k,x in SOURCE.items():
 assert S(x['path'])==x['sha256']==c['roles'][k]['actualSourceSHA256']
 assert S(D/'candidates'/f'{k}.glb')==c['roles'][k]['actualCandidateSHA256']
 for a,y in v['actualRoles'][k].items():assert S(D/'official-validation'/f'{k}-{a}.json')==y['actualReportSHA256']
for k,z in b['actualFrameNPZSHA256'].items():assert S(D/'held-render'/f'{k}.npz')==z
assets=['actual-palette-compact.jpg','actual-palette-all.jpg','actual-palette-metrics.png'];start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
rec={'id':'Q9/e33 actual standard native palette compaction','disposition':'7/7 scoped technical pass. Willow215→2 actual native skins, file −16.97%, Pilot7→1 file −.304%, exact14/14 independent native and standard loader pose/RGBA. Target skin quota errors33→0/7→0; official full strict valid false remains unchanged because both actual sources exceed original vertex/index limits. No other-engine certification or production activation.','actualSourceSHA256':{k:x['sha256']for k,x in SOURCE.items()},'actualCandidateSHA256':{k:z['actualCandidateSHA256']for k,z in c['roles'].items()},'actualPreregSHA256':S(D/'prereg.sha256'),'actualResultSHA256':S(D/'result.json'),'actualBinaryAndPoseReadbackSHA256':S(D/'independent-native-readback.json'),'actualOfficialStrictReceiptSHA256':S(D/'official-validation/receipt.json'),'actualOrdinaryHeldSHA256':S(D/'held-render/receipt.json'),'actualAssetsSHA256':{k:S(D/k)for k in assets},'actualSourceTree':'4c8752ab6f3bd27ecd5ac9314002e4b22f0e1208','actualBundleSHA256':S(D/'viewer.bundle.js'),'actualIndependentBundleRebuildExact':S(D/'viewer.bundle.js')==S('${ANIMAKE_REBUILT_PALETTE_BUNDLE}'),'actualOfficialBinarySHA256':v['actualOfficialBinarySHA256'],'actualVisualDisposition':'Personally inspected actual ordinary 6-row compact native A/B rest, motion, wink/closed-eye and role faces along with size/skeleton/strict error chart. Pixel-identical actual native render as intended, source art unchanged. Full actual 14-pair board retained.','startUTC':start,'actualSourceQualificationUTC':U('qualification.json'),'preregUTC':(D/'prereg.utc').read_text().strip(),'actualCandidateUTC':U('candidate-receipt.json'),'actualIndependentReadbackUTC':U('independent-native-readback.json'),'actualOfficialValidationUTC':U('official-validation/receipt.json'),'actualConsumerCaptureUTC':U('held-render/receipt.json'),'actualEvaluationUTC':U('result.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualMeasuredToolsSeconds':{'compaction':{k:z['actualCompactionWallSeconds']for k,z in c['roles'].items()},'independentNative':{k:z['actualIndependentRawAndPoseReadbackWallSeconds']for k,z in n['roles'].items()},'officialStrictValidator':{k:{a:z['actualSeconds']for a,z in x.items()}for k,x in v['actualRoles'].items()},'actualOrdinaryCapture':b['wallSeconds']},'scope':'Private source original GLBs and B native outputs and raw RGBA arrays preserved outside source-only handoff, derived bundle deterministic omitted. Exact user-owned native source no art changes no synthetic; no relaxed validator quota, no external service or role default.'}
assert rec['actualIndependentBundleRebuildExact']
(D/'run-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import display,Image\nP=Path('.');r=json.load(open(P/'run-receipt.json'));e=json.load(open(P/'result.json'));q=json.load(open(P/'qualification.json'));n=json.load(open(P/'independent-native-readback.json'))\nassert hashlib.sha256((P/'result.json').read_bytes()).hexdigest()==r['actualResultSHA256']\ndef show(name):\n assert hashlib.sha256((P/name).read_bytes()).hexdigest()==r['actualAssetsSHA256'][name];display(Image(filename=str(P/name)))\nprint(r['disposition']);print('Exact actual source and candidate',r['actualSourceSHA256'],r['actualCandidateSHA256']);print('Native source-only qualifications',[(k,v['actualNativeSkins'],v['actualOriginalJointCountPerSkin'],v['actualPositiveWeightJointUnion'],v['actualProspectiveGroupCounts'])for k,v in q['actualRoles'].items()]);print('Actual gates',e['gates'])",
"print('Actual independent native readback',[(k,{x:y for x,y in v.items()if x!='nativeRows'})for k,v in n['roles'].items()]);print('Actual standard load/size/strict validation',e['roles']);print('Actual strict other errors remain unchanged, not full official validation');show('actual-palette-metrics.png')",
"print('Actual ordinary native every held comparison',[(k,v)for k,v in e['actualHeldRows'].items()]);show('actual-palette-compact.jpg')",
"print('Actual tool wall times',r['actualWallElapsedSeconds'],r['actualMeasuredToolsSeconds']);print(r['actualVisualDisposition']);show('actual-palette-all.jpg')"]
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
files=['outcome.md','protocol.md','registry-check.json','qualification.json','candidate-receipt.json','independent-native-readback.json','official-validation/receipt.json','held-render/receipt.json','result.json','run-receipt.json','config.json','experiment.ipynb','prereg.sha256','prereg.utc','start.utc','qualification.log','compact.log','independent.log','official.log','capture.log','evaluation.log','viewer.mjs',*assets]+[p.name for p in D.glob('*.py')]+[f'official-validation/{k}-{a}.json'for k in SOURCE for a in ['A','B']]
for n in sorted(set(files)):
 (H/n).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['actualWallElapsedSeconds'])
