"""Native dictionary inverse from ordinary RGB only; no private acquisition/evaluation target access."""
from model import *
m=Body();lock=json.loads((D/'observations/observation-lock.json').read_text());assert lock['protocolSHA']==sha(D/'protocol.md');assert not(D/'results/candidate-freeze.json').exists()
if sum(c['qualified']for c in lock['cases'].values())<3:raise SystemExit('source qualification STOP; no fit or held')
def read(z):
 p=D/'observations'/z['file'];assert sha(p)==z['rgbSHA'];return np.asarray(Image.open(p).convert('RGB'))
obs={cid:[classes(read(x))for x in c['views']]for cid,c in lock['cases'].items()if c['qualified']}
border={cid:[[boundary_area(a),boundary_area(b)]for a,b in targets]for cid,targets in obs.items()}
rows={cid:[]for cid in obs};cache={};start=time.perf_counter();ras=0.;scoretime=0.
for k in KEYS:
 for j in range(21):
  w=j/20;key=('neutral',0.)if w==0 else (k,w)
  if key not in cache:
   t=time.perf_counter();cache[key]=[classes(m.render(m.points(k,w),y))for y in TRAIN];ras+=time.perf_counter()-t
  for cid,s in obs.items():
   t=time.perf_counter();v=[]
   for a,b,p,q in [(a,b,p,q)for (a,b),(p,q)in zip(s,cache[key])]:
    v.append({'skinIoU':iou(a,p),'garmentIoU':iou(b,q),'skinXORPixels':xor(a,p),'garmentXORPixels':xor(b,q)})
   a=float(np.mean([1-z['skinIoU']for z in v]));b=float(np.mean([1-.5*(z['skinIoU']+z['garmentIoU'])for z in v]))
   nearA=all(z['skinXORPixels']<=u[0]for z,u in zip(v,border[cid]));nearB=nearA and all(z['garmentXORPixels']<=u[1]for z,u in zip(v,border[cid]))
   rows[cid].append({'key':k,'w':w,'lossA':a,'lossB':b,'actualViews':v,'nearA':nearA,'nearB':nearB});scoretime+=time.perf_counter()-t
 print('candidate native branch bank',k,flush=True)
res={}
for cid,c in lock['cases'].items():
 if not c['qualified']:res[cid]={'qualified':False};continue
 rr=rows[cid];assert len(rr)==147;r={'qualified':True,'actualObservationBoundaryAreas':border[cid],'allActualScores':rr,'arms':{}}
 for arm in 'AB':
  z=min(rr,key=lambda x:x['loss'+arm]);k=z['key'];w=z['w'];f=D/f'results/{cid}-{arm}-P.npy';np.save(f,m.points(k,w))
  near={('neutral',0.)if x['w']==0 else(x['key'],x['w'])for x in rr if x['near'+arm]};eq={('neutral',0.)if x['w']==0 else(x['key'],x['w'])for x in rr if abs(x['loss'+arm]-z['loss'+arm])<=1e-12}
  r['arms'][arm]={'selectedKey':k,'selectedWeight':w,'actualScore':z['loss'+arm],'actualFrozenCandidatePSHA':sha(f),'nearActualUnique':len(near),'nearActualCandidates':sorted(near),'exactTiedUnique':len(eq),'exactTiedCandidates':sorted(eq)}
  print(cid,arm,k,w,z['loss'+arm],'exact tied',len(eq),'near area',len(near),flush=True)
 res[cid]=r
assert len(cache)==141
save_json(D/'results/candidate-freeze.json',{'protocolSHA':sha(D/'protocol.md'),'observationLockSHA':sha(D/'observations/observation-lock.json'),'sourceNativeFBXSHA':m.FBXSHA,'sourceNativeAtlasSHA':m.texSHA,'actualRequestedEachArmPerCase':147,'actualUniqueNativeCandidates':len(cache),'actualSharedRenderCalls':2*len(cache),'actualSharedRenderSeconds':ras,'actualSharedScoreSeconds':scoretime,'actualFitWallSeconds':time.perf_counter()-start,'cases':res})
print('FREEZE',sha(D/'results/candidate-freeze.json'))
