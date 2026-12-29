from source import *
from datetime import datetime,timezone
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import nbformat as nbf,shutil,os
for n in ('qualification-lock.sha256','source-dependencies.sha256'):
 for l in (D/n).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p)==h
# Preserve first source-reader lock with its original source.py hash assigned
# to source-first.py, other paths unchanged.
for l in (D/'qualification-lock-first.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert S(D/('source-first.py'if p=='source.py'else p))==h
assert S(D/'qualification-lock-first.sha256')==J(D/'source-reader-failure.json')['firstSourceQualificationLockSHA256']
q=J(D/'qualification.json');C=cfg();assert not q['qualified']and sum(q['actualSourceQualificationGates'].values())==3 and q['actualNewHeldSourcePosesAccessed']==0
ncomp=ns=nr=nu=0;ct=Counter();strict0=Counter();roles={}
for role,(p,h)in SRC.items():
 o=q['actualSourceRoles'][role];assert S(p)==h==o['actualSourceSHA256']
 for k,c in o['actualSourceOriginalComponents'].items():
  ncomp+=1;f=D/'private-components'/f'{k}.npz';assert S(f)==c['actualPrivateSourceComponentSHA256']
  with np.load(f)as z:assert digest(z['sourceFaceIDs'].astype('<i8'))==c['actualSourceOriginalFaceIDsSHA256'] and digest(z['originalPhysicalIDs'].astype('<i8'))==c['actualSourceOriginalPhysicalIDsSHA256']
 rows=[]
 for vv in o['actualDevelopmentRows']:
  ns+=1;id0=vv['actualState']['id'];z=D/'private-development'/f'{id0}-worlds.npz';assert S(z)==vv['actualPrivateComponentWorldsSHA256'];world=np.load(z);cc=Counter();cc0=Counter();eligible=zero=0
  for k,c in vv['actualSelectedSourceComponents'].items():assert digest(world[k])==c['actualSourceWorldSHA256']
  for x in vv['actualPairRows']:
   if not x['actualSourcePairEligible']:nu+=1;continue
   nr+=1;eligible+=1;rid=x['pairID'];meta=o['actualFixedPairMetadata'][rid];P=world[meta['actualInnerComponentKey']];pts=P[meta['actualInnerLocalSampleIndices']];assert digest(pts)==x['actualSourceQueryPointsSHA256']
   assert meta['actualInnerOriginalPhysicalSourceSampleIDs']==x['actualSourceOriginalSurfacePointIDs']
   f=D/'private-development'/f'{id0}-{rid}-crossings.npy';assert S(f)==x['actualPrivateOriginalCrossingPairArraySHA256'];p0=np.load(f);assert len(p0)==x['actualSourceStrictCrossCount']and digest(p0.astype('<i8'))==x['actualSourceOriginalFacePairIDsSHA256']
   a=Counter()
   for z in x['actualIndependentReferenceSamples']:
    d=z['actualNearestTriangleDistanceM'];w=z['actualWindingNumber'];label='unknown'if d<=C['sourceQual']['nearSurfaceAbstainM'] or w is None else 'inside'if abs(abs(w)-1)<=C['sourceQual']['windingIntegerTolerance']else 'outside'if abs(w)<=C['sourceQual']['windingIntegerTolerance']else 'unknown';assert label==z['label'];a[label]+=1
   assert a['inside']==x['actualConfidentInside']and a['outside']==x['actualConfidentOutside']and a['unknown']==x['actualUnknown']and sum(a.values())==C['sampleCount']
   cc.update(a)
   if len(p0)==0:cc0.update(a);zero+=1
  ct.update(cc);strict0.update(cc0);rows.append({'actualState':id0,'eligiblePairStates':eligible,'strictZeroPairStates':zero,'actualReferenceCounts':dict(cc),'actualStrictZeroReferenceCounts':dict(cc0)})
 roles[role]=rows
assert (ncomp,ns,nr,nu)==(25,4,29,7) and dict(ct)=={'inside':73,'outside':833,'unknown':22} and strict0['inside']==strict0['unknown']==0 and strict0['outside']==384
assert not (D/'candidate').exists() and not (D/'held').exists() and len(q['actualStrictZeroPositiveReferenceSamplePairIDs'])==0 and len(q['actualStrictZeroNegativeReferenceSamplePairIDs'])==8
end=datetime.now(timezone.utc);start=(D/'start.utc').read_text().strip()
s={'id':'Q9/e83 actual native closed-solid containment qualification STOP','disposition':'Source-only 3/4 STOP; actual original 12 strict-zero state-pairs/8 distinct genuine pairs, all384 actual inner source vertices confidently outside, zero inside. No authentic missed-inside positive support in cohort; no ray candidate, held test or source edit. AABB enclosure not solid containment.','actualSourceSHA256':{k:v[1]for k,v in SRC.items()},'actualFirstSourceQualificationLockSHA256':S(D/'qualification-lock-first.sha256'),'actualFirstSourceReaderRepairPatchSHA256':S(D/'source-reader-only.patch'),'actualFirstSourceReaderFailureReceiptSHA256':S(D/'source-reader-failure.json'),'actualRepairedSourceQualificationLockSHA256':S(D/'qualification-lock.sha256'),'actualSourceQualificationSHA256':S(D/'qualification.json'),'actualSourceWitnessBoardSHA256':S(D/'actual-source-containment-stop-board.jpg'),'actualPrivateSourceComponentHashesVerified':ncomp,'actualPrivateSourceDevelopmentWorldsHashesVerified':ns,'actualPrivateExactOriginalContactPairArraysVerified':nr,'actualExplicitIneligiblePairStateCount':nu,'actualVerifiedExistingReferencePointHashAndWindingDistanceLabelCounts':dict(ct),'actualVerifiedExistingStrictZeroReferenceCounts':dict(strict0),'actualRecomputedSourceReferenceAggregate':roles,'actualNoCandidateOrHeldSource':True,'actualSourceQualificationWallSeconds':q['actualSourceQualificationWallSeconds'],'startUTC':start,'sourceRepairedQualificationLockUTC':(D/'qualification-lock.utc').read_text().strip(),'endUTC':end.isoformat(),'actualTotalWallSeconds':(end-datetime.fromisoformat(start.replace('Z','+00:00'))).total_seconds()}
dump(D/'run-receipt.json',s)
nb=nbf.v4.new_notebook();nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'};nb.cells=[nbf.v4.new_markdown_cell((D/'outcome.md').read_text())]
codes=[
"""from pathlib import Path
import json,hashlib
from IPython.display import Image,display
P=Path('.');J=lambda f:json.loads((P/f).read_text());H=lambda f:hashlib.sha256((P/f).read_bytes()).hexdigest()
q=J('qualification.json');s=J('run-receipt.json');assert H('qualification.json')==s['actualSourceQualificationSHA256']
print(s['disposition']);print(q['actualSourceQualificationGates']);print(s['actualRecomputedSourceReferenceAggregate']);print('All original sample references',s['actualVerifiedExistingReferencePointHashAndWindingDistanceLabelCounts']);print('Strict zero references',s['actualVerifiedExistingStrictZeroReferenceCounts'])
print('Original topology-qualified own-self abstentions:')
for role,z in q['actualSourceRoles'].items():
 for rr in z['actualDevelopmentRows']:
  for k,c in rr['actualSelectedSourceComponents'].items():
   if not c['eligibleSourceClosedPose']:print(role,rr['actualState']['id'],z['actualSourceOriginalComponents'][k]['part'],c['actualSourceProperSelfPairCount'])""",
"""assert H('actual-source-containment-stop-board.jpg')==s['actualSourceWitnessBoardSHA256']
display(Image(filename='actual-source-containment-stop-board.jpg'))
print('Source-only reader implementation repair:',J('source-reader-failure.json'))
print('Exact final source qualification receipt:',s)"""]
sh=InteractiveShell.instance();os.chdir(D)
for i,code in enumerate(codes,1):
 with capture_output(stdout=True,stderr=True,display=True)as cap:z=sh.run_cell(code,store_history=False)
 assert z.error_before_exec is None and z.error_in_exec is None
 outs=[]
 if cap.stdout:outs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:outs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for o in cap.outputs:outs.append(nbf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 nb.cells.append(nbf.v4.new_code_cell(code,execution_count=i,outputs=outs))
nbf.write(nb,D/'experiment.ipynb');O=D/'handoff';O.mkdir(exist_ok=False)
files=['outcome.md','qualify-protocol.md','config.json','registry-check.json','start.utc','qualification-lock.sha256','qualification-lock.utc','qualification-lock-first.sha256','qualification-lock-first.utc','qualification-first.log','source-reader-failure.json','source-first.py','source-reader-only.patch','source-dependencies.sha256','source.py','qualify.py','qualification.json','qualification.log','board.py','actual-source-containment-stop-board.jpg','run-receipt.json','seal.py','experiment.ipynb']
for f in files:shutil.copy2(D/f,O/f)
(O/'SHA256SUMS').write_text(''.join(f'{S(p)}  {p.relative_to(O)}\n'for p in sorted(O.rglob('*'))if p.is_file()))
print('manifest',S(O/'SHA256SUMS'),'files',len(files),'reader',S(D/'experiment.ipynb'),'receipt',S(D/'run-receipt.json'),'wall',s['actualTotalWallSeconds'])
