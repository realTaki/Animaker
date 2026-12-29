"""One independent postfreeze evaluation of actual author target geometry, new held views and original native diagnostic pose."""
from model import *
from base.qa.strict_crossing_gate import exact
from scipy.spatial.transform import Rotation
import importlib.util
m=Body();start=time.perf_counter();fr=json.loads((D/'results/candidate-freeze.json').read_text());ob=json.loads((D/'observations/observation-lock.json').read_text());truth=json.loads((D/'truth-private/target-lock.json').read_text())
assert fr['protocolSHA']==sha(D/'protocol.md')==ob['protocolSHA'] and fr['observationLockSHA']==sha(D/'observations/observation-lock.json')and ob['actualPrivateTargetLockSHA']==sha(D/'truth-private/target-lock.json')
assert not(D/'results/evaluation.json').exists()
# Exact prior verified source-native rig extraction (source original rest arrays and weights, no transfer fit).
import os
sourcehelper=Path(os.environ['ANIMAKE_Q9E48_DEPS'])/'prior_native_rig_source.py';spec=importlib.util.spec_from_file_location('q9e6_native_source',sourcehelper);smod=importlib.util.module_from_spec(spec);spec.loader.exec_module(smod)
b,g,r=smod.load(S,False);assert np.array_equal(b['P'],m.P[:m.body_n])and np.array_equal(g['P'],m.P[m.body_n:])and np.array_equal(b['F'],m.F[:m.body_t])and np.array_equal(g['F'],m.F[m.body_t:]-m.body_n)
assert np.array_equal(b['UV'][:,:,0],m.UV[:m.body_t])and np.array_equal(g['UV'][:,:,0],m.UV[m.body_t:])
bones,B,par=r;bn=list(bones);assert len(B)==107;J=np.vstack((b['J'],g['J']));W=np.vstack((b['W'],g['W']));IB=np.linalg.inv(B)
L=np.stack([IB[par[i]]@p if par[i]>=0 else p for i,p in enumerate(B)])
def matrix_field(spec):
 ll=L.copy()
 for nm,(axis,deg)in spec.items():
  j=bn.index(nm);sc=np.linalg.norm(ll[j,:3,:3],axis=0);q=Rotation.from_matrix(ll[j,:3,:3]/sc);ll[j,:3,:3]=(q*Rotation.from_euler(axis,deg,degrees=True)).as_matrix()*sc
 G={}
 def place(i):
  if i not in G:G[i]=place(int(par[i]))@ll[i]if par[i]>=0 else ll[i]
  return G[i]
 return np.stack([place(i)for i in range(len(B))])@IB
poses={'rest':{},'nativeDiagnosticBend':{'Spine':('x',20),'Chest':('x',10)},'nativeDiagnosticSide':{'Spine':('z',15),'Chest':('z',10)}};mf={k:matrix_field(v)for k,v in poses.items()}
assert np.max(abs(mf['rest']-np.eye(4)))<1e-12
def skin(P,name):
 p=np.c_[P,np.ones(len(P))];t=np.einsum('nkij,nj->nki',mf[name][J],p)[:,:,:3];return np.einsum('nk,nki->ni',W,t)
resterr=float(np.max(np.linalg.norm(skin(m.P,'rest')-m.P,axis=1))*1000);assert resterr<1e-6
selected=np.any(m.exact_support[m.F],axis=1)
def physical(P):
 f=m.F;v=P[f];bad=set(np.flatnonzero(np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)<1e-12).tolist());pairs=set(map(tuple,exact(P,f,selected).tolist()))
 return pairs,bad
def cats(s):
 return {'bodySelf':sum(a<m.body_t and b<m.body_t for a,b in s),'garmentSelf':sum(a>=m.body_t and b>=m.body_t for a,b in s),'bodyGarmentCross':sum(a<m.body_t<=b for a,b in s)}
def maskscore(s,p):
 a,b=classes(s);x,y=classes(p)
 return {'skinIoU':iou(a,x),'garmentIoU':iou(b,y),'wholeObservedForegroundIoU':iou(a|b,x|y)}
H=D/'results/held';H.mkdir(exist_ok=True);res={};trainpan=[];heldpan=[]
for cid,c in fr['cases'].items():
 t=truth[cid]
 if not c['qualified']:
  res[cid]={'sourceQualified':False,'sourceTruthQualification':t,'notFittedOrHeld':True};continue
 pp=D/f'truth-private/{cid}-P.npy';assert sha(pp)==t['actualTargetPSHA'];P=np.load(pp);assert np.array_equal(P,m.points(t['actualAuthorKey'],1))
 move=np.linalg.norm(P-m.P,axis=1)>1e-7;activeB=np.flatnonzero(move[:m.body_n]);activeG=np.flatnonzero(move[m.body_n:])+m.body_n;vis=[]
 row={'sourceQualified':True,'actualSourceTruth':t,'arms':{},'train':{},'held':{},'nativeStress':{}}
 for y in TRAIN:
  ref,own,hit=m.render(P,y,extra=True);im=np.asarray(Image.open(D/f'observations/{cid}-{y:+d}.png').convert('RGB'));assert np.array_equal(ref,im)
  vis.extend(m.visible_body_vertex_ids(hit).tolist())
 hidden=np.setdiff1d(activeB,np.unique(vis));assert len(hidden)==t['hiddenSignificantBodyActiveV']
 row['actualHiddenBodySupportCount']=len(hidden);row['actualVisibleBodySupportCount']=len(activeB)-len(hidden)
 pred={}
 for a,z in c['arms'].items():
  f=D/f'results/{cid}-{a}-P.npy';assert sha(f)==z['actualFrozenCandidatePSHA'];q=np.load(f);k=z['selectedKey'];w=z['selectedWeight'];assert np.array_equal(q,m.points(k,w));pred[a]=q
  amb=[]
  for key,wt in z['nearActualCandidates']:
   v=m.P if key=='neutral'else m.points(key,wt);amb.append({'candidateKey':key,'candidateWeight':wt,'trueActiveHiddenRMSMM':norm(v[hidden],P[hidden])['RMSMM']})
  u=[x['trueActiveHiddenRMSMM']for x in amb];assert len(u)==z['nearActualUnique'] and len(u)
  row['arms'][a]={'selectedKey':k,'selectedWeight':w,'correctNativeFamily':k==t['actualAuthorKey'],'weightAbsError':abs(w-1),'actualTrainScore':z['actualScore'],'actualExactTiedUnique':z['exactTiedUnique'],'actualNearUnique':z['nearActualUnique'],'actualNearHiddenRMSRangeMM':[float(min(u)),float(max(u))],'actualNearHiddenSourceErrors':amb,'actualNearFamilies':sorted({x[0]for x in z['nearActualCandidates']}),'nativeBodyActive':norm(q[activeB],P[activeB]),'nativeHiddenBodyActive':norm(q[hidden],P[hidden]),'nativeBodyUnion':norm(q[:m.body_n][m.active[:m.body_n]],P[:m.body_n][m.active[:m.body_n]]),'nativeGarmentActive':norm(q[activeG],P[activeG]),'nativeAll':norm(q,P),'outsideDictionaryExact':bool(np.array_equal(q[~m.exact_support],P[~m.exact_support]))}
 for y in TRAIN:
  ref=np.asarray(Image.open(D/f'observations/{cid}-{y:+d}.png').convert('RGB'));pics=[ref];v={}
  for arm in 'AB':
   im=m.render(pred[arm],y);pics.append(im);v[arm]=maskscore(ref,im)
  s,g0=classes(ref);pan=np.full_like(ref,240);pan[s]=[225,157,124];pan[g0]=[49,80,150];pics.append(pan)
  trainpan.append((f'{t["actualAuthorKey"]} / {y:+d}° actual train',pics));row['train'][str(y)]=v
 for y in HELD:
  ref,own,hit=m.render(P,y,384,True);q=source_qual(ref,own);v={'sourceQualification':q,'actualSourceRGBSHA':save_rgb(H/f'{cid}-source-{y:+d}.png',ref),'arms':{}};ps=[ref]
  for a in 'AB':
   out=m.render(pred[a],y,384);v['arms'][a]={'actualRGBSHA':save_rgb(H/f'{cid}-{a}-{y:+d}.png',out),**maskscore(ref,out),'actualByteExactRGB':bool(np.array_equal(ref,out))};ps.append(out)
  s,g0=classes(ref);p=np.full_like(ref,240);p[s]=[225,157,124];p[g0]=[49,80,150];ps.append(p)
  heldpan.append((f'{t["actualAuthorKey"]} {y:+d}° actual held {"eligible"if q["sourceQualified"]else"abstain"}',ps));row['held'][str(y)]=v
 for state in poses:
  tP=skin(P,state);pairs,bad=physical(tP);v={'trueSourceStrictPairs':len(pairs),'trueSourceStrictByCategory':cats(pairs),'trueSourceDegenerates':len(bad),'actualSourceNativePoseMaxMotionMM':float(np.linalg.norm(tP-P,axis=1).max()*1000),'arms':{}}
  cache={}
  for a in 'AB':
   q=skin(pred[a],state);pa,ba=(pairs,bad)if np.array_equal(q,tP)else physical(q);new=pa-pairs
   v['arms'][a]={'actualStrictPairs':len(pa),'actualStrictByCategory':cats(pa),'newStrictPairIDs':sorted(new),'newStrictByCategory':cats(new),'removedPairs':len(pairs-pa),'actualDegenerateCount':len(ba),'newDegenerateIDs':sorted(ba-bad),'outsideDictionaryNativePosedRowsExact':bool(np.array_equal(q[~m.exact_support],tP[~m.exact_support]))}
  row['nativeStress'][state]=v
 ys=[int(y)for y,v in row['held'].items()if v['sourceQualification']['sourceQualified']];ok=len(ys)>=3 and min(ys,default=0)<0<max(ys,default=0)
 for a,z in row['arms'].items():
  z['heldQualifiedYaws']=ys
  for k in ('skinIoU','garmentIoU','wholeObservedForegroundIoU'):
   zz=[x['arms'][a][k]for y,x in row['held'].items()if x['sourceQualification']['sourceQualified']];z['heldMean'+k]=float(np.mean(zz))if zz else None
  z['actualNewStrictOccurrences']=sum(len(v['arms'][a]['newStrictPairIDs'])for v in row['nativeStress'].values());z['actualNewDegenerateOccurrences']=sum(len(v['arms'][a]['newDegenerateIDs'])for v in row['nativeStress'].values())
  z['gates']={'familyStrength':z['correctNativeFamily']and z['weightAbsError']<=.05,'bodyActiveAndHiddenGeometry':z['nativeBodyActive']['RMSMM']<=1 and z['nativeHiddenBodyActive']['RMSMM']<=1 and z['nativeBodyUnion']['RMSMM']<=.5,'garmentGeometry':z['nativeGarmentActive']['RMSMM']<=1 and z['nativeGarmentActive']['p95MM']<=2,'actualHeldQualificationAndIoU':ok and min(z['heldMeanskinIoU'],z['heldMeangarmentIoU'],z['heldMeanwholeObservedForegroundIoU'])>=.98,'sourceRelativePhysical':z['actualNewStrictOccurrences']==0 and z['actualNewDegenerateOccurrences']==0,'outsideAndBindingExact':z['outsideDictionaryExact']and all(v['arms'][a]['outsideDictionaryNativePosedRowsExact']for v in row['nativeStress'].values())};z['pass']=all(z['gates'].values())
 res[cid]=row;print(cid,t['actualAuthorKey'],{a:{'candidate':[z['selectedKey'],z['selectedWeight']],'bodyRMS':z['nativeBodyActive']['RMSMM'],'hiddenRMS':z['nativeHiddenBodyActive']['RMSMM'],'garmentRMS':z['nativeGarmentActive']['RMSMM'],'nearN':z['actualNearUnique'],'nearWorstHiddenRMS':z['actualNearHiddenRMSRangeMM'][1],'heldIoU':[z['heldMeanskinIoU'],z['heldMeangarmentIoU']],'newPairs':z['actualNewStrictOccurrences'],'gates':z['gates']}for a,z in row['arms'].items()},flush=True)
agg={}
for a in 'AB':
 zs=[v['arms'][a]for v in res.values()if v['sourceQualified']]
 mean=lambda arr:float(np.mean(arr))
 agg[a]={'actualEligibleCases':len(zs),'actualCasesPassing':sum(z['pass']for z in zs),'meanBodyActiveRMSMM':mean([z['nativeBodyActive']['RMSMM']for z in zs]),'meanHiddenActiveRMSMM':mean([z['nativeHiddenBodyActive']['RMSMM']for z in zs]),'meanGarmentActiveRMSMM':mean([z['nativeGarmentActive']['RMSMM']for z in zs]),'meanNearWorstHiddenRMSMM':mean([z['actualNearHiddenRMSRangeMM'][1]for z in zs]),'meanNearCandidates':mean([z['actualNearUnique']for z in zs]),'actualNewStrictOccurrences':sum(z['actualNewStrictOccurrences']for z in zs),'actualNewDegenerateOccurrences':sum(z['actualNewDegenerateOccurrences']for z in zs)}
 for k in('heldMeanskinIoU','heldMeangarmentIoU','heldMeanwholeObservedForegroundIoU'):
  vals=[z[k]for z in zs if z[k]is not None];agg[a][k]=mean(vals)if len(vals)==len(zs)else None
A,Bb=agg['A'],agg['B'];threshold=lambda v:.8*v if v>.1 else v+.05
gates={'bodyShapeBenefitOrNoninferior':Bb['meanBodyActiveRMSMM']<=threshold(A['meanBodyActiveRMSMM']),'hiddenShapeBenefitOrNoninferior':Bb['meanHiddenActiveRMSMM']<=threshold(A['meanHiddenActiveRMSMM']),'heldSkinAndGarmentNoninferior':all(Bb[k]>=A[k]-.01 for k in ('heldMeanskinIoU','heldMeangarmentIoU')),'noGreaterNovelPhysical':Bb['actualNewStrictOccurrences']<=A['actualNewStrictOccurrences'] and Bb['actualNewDegenerateOccurrences']<=A['actualNewDegenerateOccurrences'],'BAbsoluteAllEligible':Bb['actualCasesPassing']==Bb['actualEligibleCases']}
amb={'nearCandidateCountReductionAtLeastHalfCases':sum(v['arms']['B']['actualNearUnique']<=.75*v['arms']['A']['actualNearUnique']for v in res.values()if v['sourceQualified'])>=.5*Bb['actualEligibleCases'],'meanWorstHiddenRMSReductionOrNoninferior':Bb['meanNearWorstHiddenRMSMM']<=threshold(A['meanNearWorstHiddenRMSMM'])}
headers=['actual source RGB','A skin cue','B skin+cloth cue','source RGB mask classes']
boards={'train':board(trainpan,headers,'Actual authored clothed source, skin-only vs garment-boundary fit',D/'actual-train-board.jpg',cell=208),'held':board([v for i,v in enumerate(heldpan)if i%5 in(0,2,4)],headers,'Actual new held views; fixed prior and genuine source observations',D/'actual-held-board.jpg',cell=208)}
out={'protocolSHA':sha(D/'protocol.md'),'actualCandidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'sourceActualPrivateTargetLockSHA':sha(D/'truth-private/target-lock.json'),'actualNativeRigJointCount':len(B),'actualNativeRigSourceHelperSHA':sha(sourcehelper),'actualActualNativeRestLBSErrorMM':resterr,'actualNativeBodyNegativeWeightRows':b['native_negative_rows'],'actualNativeGarmentNegativeWeightRows':g['native_negative_rows'],'actualSelectedPhysicalFaces':int(selected.sum()),'allActualNativeTriangles':len(m.F),'actualCases':res,'aggregate':agg,'relativeGates':gates,'ambiguityGates':amb,'actualBoardSHA':boards,'actualEvaluationSeconds':time.perf_counter()-start,'scope':'Actual same-source native authored fitted garment and hidden body function retrieval, known exact prior. No cross-identity, arbitrary garment, captured source image, engine or art claim.'}
save_json(D/'results/evaluation.json',out);print('FINAL',sha(D/'results/evaluation.json'),json.dumps(agg,indent=2),gates,amb,flush=True)
