"""Verify only existing immutable bytes and saved native samples. Never pose source or access held."""
from source import *
from datetime import datetime,timezone
import shutil,os,nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
def J(p):return json.loads(Path(p).read_text())
for n in ('qualification-lock.sha256','dependency-pins.sha256'):
 for line in (D/n).read_text().splitlines():
  h,f=line.split(maxsplit=1);p=Path(f);assert S(p if p.is_absolute() else D/p)==h
for k,h in EXPECT.items():assert S(PATHS[k])==h
q=J(D/'qualification.json');r=J(D/'witness-relationship.json');assert not q['qualified'] and q['actualHeldIntermediateStatesAccessed']==0
assert q['actualDevelopmentNovelDistinctOriginalPairIDs']==q['actualDevelopmentIntervalsWithNovelPairs']==0 and r['knownPriorPairAbsentFromNovelDenominatorBecauseEndpointCovered'] and r['qualificationSHA256']==S(D/'qualification.json')
times={};rows=[]
for i in q['actualDevelopmentRows']:
 e=set();m=set()
 for g,key in ((e,'actualEndpointSource'),(m,'actualDevelopmentIntermediateSource')):
  for x in i[key]:
   t=x['sourceTimeSeconds'];f=D/'private-development'/f't{round(t*800000):07}.npz';assert S(f)==x['actualPrivateSourcePoseAndPairSHA256']
   z=np.load(f);assert digest(z['P'].astype('<f8'))==x['actualSourcePhysicalPoseSHA256'] and digest(z['pairs'])==x['actualStrictOriginalPairIDsSHA256'] and len(z['pairs'])==x['actualStrictOriginalPairCount']
   g.update(map(tuple,z['pairs'].tolist()));times[t]=f
 assert len(e)==i['actualEndpointOriginalPairUnionCount'] and len(m)==i['actualIntermediateOriginalPairUnionCount'] and len(m-e)==0
 rows.append([i['intervalID'],len(e),len(m),len(m-e),i['actualLinearEndpointSweptAABBCandidateCount']])
assert len(times)==53 and set(times.values())==set((D/'private-development').glob('*.npz'))
held=[t for x in J(D/'locked-schedule.json')['intervals'] if x['split']=='held' for t in x['actualIntermediateSeconds']]
assert not set(held)&set(times)
for x in r['actualNewSamples']:
 z=np.load(times[x['actualSourceTimeSeconds']]);assert S(times[x['actualSourceTimeSeconds']])==x['privateSourcePoseSHA256']
 assert (tuple(r['actualSameOriginalPhysicalFacePairIDs']) in set(map(tuple,z['pairs'])))==x['knownPriorPairPresentInThisActualNewSample']
assert not (D/'candidate').exists() and not (D/'held').exists()
end=datetime.now(timezone.utc);start=(D/'start.utc').read_text().strip()
rec={'id':'Q9/e71 authentic native linear sweep qualification STOP','disposition':'Source-only STOP 1/3: 53 actual source states, zero novel stable original source pair IDs in zero fresh development intervals; bounded broadphase passes. Prior known pair already present at new right endpoint. No proxy candidate or held evaluation; sampled result cannot certify continuous contact.','actualOriginalInputsVerified':True,'actualOriginalSourceSHA256':EXPECT['native'],'actualQualificationLockSHA256':S(D/'qualification-lock.sha256'),'actualScheduleSHA256':S(D/'locked-schedule.json'),'actualQualificationSHA256':S(D/'qualification.json'),'actualWitnessRelationshipSHA256':S(D/'witness-relationship.json'),'actualBoardSHA256':S(D/'actual-source-sweep-stop-board.jpg'),'actualSavedPrivateDistinctSourceStateAndPairHashesVerified':len(times),'actualRecomputedUnionRows':rows,'actualRecomputedUnionRowColumns':['interval','endpointPairUnion','intermediatePairUnion','novelPairs','originalSweptAABBCandidateCount'],'actualHeldIntermediateStatesAccessed':0,'actualNoProxyCandidate':True,'startUTC':start,'sourceQualificationLockUTC':(D/'qualification-lock.utc').read_text().strip(),'sourceQualificationUTC':datetime.fromtimestamp((D/'qualification.json').stat().st_mtime,timezone.utc).isoformat(),'endUTC':end.isoformat(),'actualTotalWallElapsedSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds(),'actualSourceOnlyQualificationWallSeconds':q['actualSourceOnlyWallSeconds'],'actualVisualScope':'True saved source geometry contact witness x-ray and sampled pair counts, no proxy render or swept proof.'}
with (D/'run-receipt.json').open('x')as f:json.dump(rec,f,indent=2);f.write('\n')
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=[
"""from pathlib import Path
import json,hashlib
from IPython.display import Image,display
P=Path('.');J=lambda f:json.loads((P/f).read_text());q=J('qualification.json');s=J('run-receipt.json');r=J('witness-relationship.json')
assert hashlib.sha256((P/'qualification.json').read_bytes()).hexdigest()==s['actualQualificationSHA256']
print(s['disposition']);print('Original source:',q['actualSourceSHA256'])
print('Columns:',s['actualRecomputedUnionRowColumns'])
for row in s['actualRecomputedUnionRows']:print(row)
print('Source qualification gates:',q['gates']);print('Actual qualification seconds:',q['actualSourceOnlyWallSeconds'])
print('Same prior actual witness:',r['actualSameOriginalPhysicalFacePairIDs'])
for x in r['actualNewSamples']:print(x['actualSourceTimeSeconds'],x['actualSourceProperStrictPairCount'],x['knownPriorPairPresentInThisActualNewSample'],x['isActualNewEndpoint'])""",
"""assert hashlib.sha256((P/'actual-source-sweep-stop-board.jpg').read_bytes()).hexdigest()==s['actualBoardSHA256']
display(Image(filename=str(P/'actual-source-sweep-stop-board.jpg')))
print('Final source-only receipt:',s)"""]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:v=sh.run_cell(code,store_history=False)
 assert v.error_before_exec is None and v.error_in_exec is None
 outs=[]
 if cap.stdout:outs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:outs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:outs.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=outs))
nbf.write(nb,D/'experiment.ipynb');H=D/'handoff';H.mkdir(exist_ok=False)
files=['outcome.md','qualify-protocol.md','config.json','registry-check.json','start.utc','qualification-lock.sha256','qualification-lock.utc','dependency-pins.sha256','source.py','schedule.py','locked-schedule.json','broadphase.py','qualify.py','qualification.json','qualification.log','witness_relationship.py','witness-relationship.json','witness-relationship.log','board.py','actual-source-sweep-stop-board.jpg','seal.py','run-receipt.json','experiment.ipynb']
for f in files:shutil.copy2(D/f,H/f)
(H/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(H)}\n'for p in sorted(H.rglob('*'))if p.is_file()))
print('manifest',S(H/'SHA256SUMS'),'files',len(files),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'))
