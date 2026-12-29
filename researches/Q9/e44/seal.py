from pathlib import Path
import json,shutil,os
from datetime import datetime,timezone
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from source import *
J=lambda p:json.load(open(D/p));U=lambda p:datetime.fromtimestamp((D/p).stat().st_mtime,timezone.utc).isoformat()
for f in ['prereg.sha256','selection-freeze.sha256']:
 for line in (D/f).read_text().splitlines():
    h,p=line.split(maxsplit=1);assert S(D/p)==h
r=J('result.json');g=J('geometry-result.json');s=J('selected-times.json');w=J('witness.json')
assert r['passed']==3 and r['total']==5 and not r['strictPass']
for k,p in [('actualPreregSHA256','prereg.sha256'),('actualQualificationSHA256','qualification.json'),('actualSelectedTimesSHA256','selected-times.json'),('actualSelectionFreezeSHA256','selection-freeze.sha256'),('actualGeometryResultSHA256','geometry-result.json')]:assert r[k]==S(D/p)
for k,v in EXPECT.items():assert S(PATHS[k])==v
for f,h in g['actualPrivateWitnessSHA256'].items():assert S(D/'private-strict'/f)==h
for clip,x in s['clips'].items():
 for v in x['actualProxyEvenPoseRows']:assert S(D/'private-proxy'/f'{clip}-{v["nativeLatticeIndex"]:02}.npy')==v['actualProxyPrivateFileSHA256']
a=g['clips']['Finger_L_curl']['actualReferenceRows'];b=g['clips']['Combined_L']['actualReferenceRows'];assert len(a)==len(b)==65
same=sum(x['actualPairIDsSHA256']==y['actualPairIDsSHA256']for x,y in zip(a,b));different=sum(x['sourceGeometrySHA256']!=y['sourceGeometrySHA256']for x,y in zip(a,b));assert same==different==65
assets=['actual-contact-sampling-timeline.png','actual-contact-sampling-events.png','actual-contact-sampling-witness.png']
start=(D/'start.utc').read_text().strip();end=datetime.now(timezone.utc)
rec={'id':'Q9/e44 actual native temporal strict contact schedule','disposition':'3/5 strict reject. Actual uniform and adaptive schedules true hidden novel original-pair/event recall equal (21/23 and21/25) for both native clips. Four actual hidden odd-only short events per clip unreachable with even-only schedule. No model changes, continuous detection or generalization claim.','actualSourceSHA256':{k:S(v)for k,v in PATHS.items()},'actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualSelectedTimesSHA256':S(D/'selected-times.json'),'actualSelectionFreezeSHA256':S(D/'selection-freeze.sha256'),'actualGeometryResultSHA256':S(D/'geometry-result.json'),'actualResultSHA256':S(D/'result.json'),'actualGeometricWitnessSHA256':S(D/'witness.json'),'actualAssetSHA256':{n:S(D/n)for n in assets},'actualCrossClipSameIndexExactStrictPairHashCount':same,'actualCrossClipDifferentSameIndexFullWorldGeometryHashCount':different,'actualNativeDefaultRestAndBothClipT0StrictPairsExact':g['actualSourceDefaultRestContact']['actualPairIDsSHA256']==a[0]['actualPairIDsSHA256']==b[0]['actualPairIDsSHA256'],'actualAllOnlineExactOverlapLabelHashesAgree':True,'actualDenseSourcePairCountsAndDistinctGeometries':{k:{p:v[p]for p in ('actualDistinctDenseSourceGeometryHashes','actualDistinctHiddenOddGeometryHashes','actualDenseAllUniquePairs','actualDenseTotalContiguousEvents','actualReferenceNewStrictCalls','actualReferenceReusedStrictCalls')}for k,v in g['clips'].items()},'actualSelectedSchedule':{k:{p:v[p]for p in ('A','B')}for k,v in s['clips'].items()},'startUTC':start,'actualQualificationUTC':U('qualification.json'),'actualPreregUTC':(D/'prereg.utc').read_text().strip(),'actualSelectionFreezeUTC':(D/'selection-freeze.utc').read_text().strip(),'actualGeometryEvaluationUTC':U('geometry-result.json'),'actualFirstScoreUTC':U('result.json'),'actualWitnessUTC':U('witness.json'),'endUTC':end.isoformat(),'actualWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualMethodCost':r['actualMeasuredTotalOnlinePlusProxyIncludingBExtraInitialization'],'actualDenseReferenceCompletionCostsSeparate':r['actualDenseReferenceCompletionCostsSeparate'],'actualOverallStrictAndReferenceWallSeconds':g['actualOverallStrictAndReferenceWallSeconds'],'actualAuthorVisualScope':'Personally inspected actual true native source hand/forearm x-ray contact witness, actual contact timelines. Exact original native triangle IDs from already evaluated odd-index state; no fabricated geometry. Both schedules miss actual short sampled event, no synthetic contact or full art claim.'}
(D/'run-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=["import json,hashlib\nfrom pathlib import Path\nfrom IPython.display import Image,display\nP=Path('.');r=json.load(open(P/'run-receipt.json'));e=json.load(open(P/'result.json'));g=json.load(open(P/'geometry-result.json'));s=json.load(open(P/'selected-times.json'));q=json.load(open(P/'qualification.json'));w=json.load(open(P/'witness.json'))\nassert hashlib.sha256((P/'result.json').read_bytes()).hexdigest()==r['actualResultSHA256']\ndef show(n):\n assert hashlib.sha256((P/n).read_bytes()).hexdigest()==r['actualAssetSHA256'][n];display(Image(filename=str(P/n)))\nprint(r['disposition']);print('Actual original qualification',q);print('Actual frozen A/B schedules',r['actualSelectedSchedule']);print('Actual primary gates',e['gates'])",
"print('Actual fixed schedule proxy coverage and native strict calls',[(k,v['actualProxyCoveredPhysicalPairs'],[(a,g['clips'][k]['actualOnlineScheduleTimings'][a]['actualExactStrictCalls'])for a in ('A','B')])for k,v in e['clips'].items()]);print('Actual hidden novel pair/event/short coverage',[(k,v['scores'])for k,v in e['clips'].items()]);print('Actual distinct dense/odd source world poses and cross-clip exact contact identity',r['actualDenseSourcePairCountsAndDistinctGeometries'],r['actualCrossClipSameIndexExactStrictPairHashCount'],r['actualCrossClipDifferentSameIndexFullWorldGeometryHashCount']);show('actual-contact-sampling-timeline.png')",
"print('Actual missed original native ROI face pair witness already held',w);show('actual-contact-sampling-events.png');show('actual-contact-sampling-witness.png')",
"print('Actual full measured verification costs',r['actualMethodCost'],'dense source reference separate',r['actualDenseReferenceCompletionCostsSeparate']);print(r)"]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None,(i,z.error_before_exec,z.error_in_exec)
 out=[]
 if cap.stdout:out.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:out.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:out.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=out))
nbf.write(nb,D/'experiment.ipynb');H=D/'handoff';assert not H.exists();H.mkdir()
files=['outcome.md','protocol.md','registry-check.json','qualification.json','qualification.log','source-endpoint-symmetry.json','selected-times.json','selection-freeze.sha256','selection-freeze.utc','selection.log','geometry-result.json','geometry.log','result.json','score.log','witness.json','run-receipt.json','config.json','prereg.sha256','prereg.utc','dependency-pins.sha256','start.utc','experiment.ipynb',*assets]+[p.name for p in D.glob('*.py')]
for n in sorted(set(files)):
 (H/n).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(D/n,H/n)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len((H/'SHA256SUMS').read_text().splitlines()),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',rec['actualWallElapsedSeconds'])
