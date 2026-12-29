"""Only observed source and neutral RGB; never import private acquisition target key or source geometry evidence."""
from alpha_model import *
import time
m=Head();lock=json.loads((D/'observations/observation-lock.json').read_text());assert lock['protocolSHA']==sha(D/'protocol.md');assert not(D/'results/candidate-freeze.json').exists()
dev=json.loads((D/'binary-calibration.json').read_text());th=dev['selectedThreshold'];al=dev['selectedConstantOpacity'];assert th==.1 and al==.15
if sum(v['qualified']for v in lock['cases'].values())<2:raise SystemExit('SOURCE QUALIFICATION STOP; no bank/held')
obs={}
def read(v):
 p=D/'observations'/v['file'];assert sha(p)==v['rgbSHA'];return np.asarray(Image.open(p).convert('RGB'))
n=[read(lock['neutral'][str(y)])for y in TRAIN]
for cid,v in lock['cases'].items():
 if v['qualified']:obs[cid]=[read(z)for z in v['views']]
start=time.perf_counter();rows={c:{a:[]for a in 'AB'}for c in obs};cache={};actual_candidate_requests=0;time_raster=0.;time_comp={'A':0.,'B':0.};time_score={'A':0.,'B':0.}
for k in KEYS:
 for j in range(21):
  w=j/20;key=('neutral',0.)if w==0 else (k,w);actual_candidate_requests+=1
  if key not in cache:
   r={'A':[],'B':[]};p=m.points(k,w)
   for y in TRAIN:
    t=time.perf_counter();f=m.fragments(p,y,256);time_raster+=time.perf_counter()-t
    for arm in 'AB':
     t=time.perf_counter();im=composite_fast(f,th,al)if arm=='A'else composite_fast(f);time_comp[arm]+=time.perf_counter()-t;r[arm].append(im)
   cache[key]=r
  for cid,target in obs.items():
   for arm in 'AB':
    t=time.perf_counter();scores=[loss(s,im,n0)for s,im,n0 in zip(target,cache[key][arm],n)];time_score[arm]+=time.perf_counter()-t
    rows[cid][arm].append({'key':k,'weight':w,'loss':float(np.mean(scores)),'views':scores})
 print('native branch bank complete',k,flush=True)
result={}
for cid,case in lock['cases'].items():
 if not case['qualified']:result[cid]={'qualified':False};continue
 r={'qualified':True,'arms':{}}
 for arm,rr in rows[cid].items():
  win=min(rr,key=lambda z:z['loss']);k=win['key'];w=win['weight'];P=m.points(k,w);f=D/f'results/{cid}-{arm}-P.npy';np.save(f,P)
  near=[z for z in rr if z['loss']<=win['loss']+.002];eq=[z for z in rr if abs(z['loss']-win['loss'])<=1e-12]
  r['arms'][arm]={'selected':win,'actualFrozenCandidatePSHA':sha(f),'actualScoreLog':rr,'sampledNearCount':len(near),'sampledNearFamilies':sorted({z['key']for z in near}),'sampledNearWeights':[min(z['weight']for z in near),max(z['weight']for z in near)],'equalBestCount':len(eq),'equalBest':eq}
  print(cid,arm,win,'near',r['arms'][arm]['sampledNearCount'],flush=True)
 result[cid]=r
assert actual_candidate_requests==105 and len(cache)==101
save_json(D/'results/candidate-freeze.json',{'protocolSHA':sha(D/'protocol.md'),'actualObservationLockSHA':sha(D/'observations/observation-lock.json'),'actualDevCalibrationSHA':sha(D/'binary-calibration.json'),'sourceNativeFBXSHA':m.FBXSHA,'sourceNativeAtlasSHA':m.atlasSHA,'actualCandidateRequestsEachArmPerCase':105,'actualUniqueNativeGeometryCandidates':101,'actualSharedFragmentRenders':202,'actualSharedRasterSeconds':time_raster,'actualArmCompositeSeconds':time_comp,'actualArmScoreSeconds':time_score,'actualFitWallSeconds':time.perf_counter()-start,'cases':result})
print('FREEZE',sha(D/'results/candidate-freeze.json'))
