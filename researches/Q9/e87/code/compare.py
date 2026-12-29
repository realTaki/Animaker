"""One prospectively locked matched exact full-vs-incremental benchmark; no source changes or fit."""
from source import *
from incremental import full,Incremental
import subprocess,time
from base.qa.render_views import Camera,raster,clay
from PIL import Image,ImageDraw,ImageFont
ORDER={'WillowBlink':('A','B'),'WillowSmile':('B','A'),'SickBlink':('A','B')}
def load_block(k,row):
 p=D/'source-private'/k;F=np.load(p/'F.npy',allow_pickle=False);assert hf(p/'F.npy')==row['actualRawFaceFileSHA']and ah(F)==row['actualRawFaceIdentitySHA']
 F.flags.writeable=False;P=[]
 for s in row['states']:
  fn=p/f"P-{s['index']:02d}.npy";a=np.load(fn,allow_pickle=False);assert hf(fn)==s['sourceRawPFileSHA']and ah(a)==s['sourceRawPSHA'];a.flags.writeable=False;P.append(a)
 return F,P
def arm(name,F,ps,rows):
 z=[];de=[];rr=[];allf=np.ones(len(F),bool);begin=time.perf_counter()
 if name=='B':cache=Incremental(F)
 init=time.perf_counter()-begin;all_seconds=init
 for i,p in enumerate(ps):
  t=time.perf_counter()
  if name=='A':
   pair,deg,rc=full(p,F,allf);rec={'firstFull':i==0,'selectedOriginalFaces':len(F),'rawNeighborOccurrences':rc['rawNeighborOccurrences'],'originalStrictPredicateCalls':1,'recomputedPairs':len(pair)}
  else:pair,deg,rec=cache.step(p)
  sec=time.perf_counter()-t;all_seconds+=sec
  # Output receipts outside both timing intervals.
  pair=pair.copy();deg=deg.copy();z.append(pair);de.append(deg);rr.append({'sourceIndex':i,'timeS':rows[i]['timeS'],'seconds':sec,'strictPairCount':len(pair),'strictPairArraySHA':ah(pair),'degenerateCount':len(deg),'degenerateArraySHA':ah(deg),**rec})
 return z,de,rr,all_seconds,init
def setof(a):return set(map(tuple,a.tolist()))
def report_images(out,result,all_data,labels):
 n=240;rowh=270;im=Image.new('RGB',(4*(n+6)+16,76+len(result)*rowh),'#eef2f7');d=ImageDraw.Draw(im);font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
 d.text((8,7),'Actual native source motion / exact changed-face contact QA',font=font(22),fill='#263849')
 for i,v in enumerate(('original first state','original changed state','changed visible faces','new strict visible faces')):d.text((8+i*(n+6),43),v,font=font(14),fill='#263849')
 for k,(name,r)in enumerate(result.items()):
  F,P=all_data[name];idx=BLOCKS[name]['canonicalIndices'][1];a,b=P[0],P[idx];p0=(a.min(0)+a.max(0))/2;span=float(np.ptp(a,axis=0).max()*1.2);cam=Camera(p0,span,0,0,(512,512))
  h0,_,_=raster(cam(a),F,cam.size,one_sided=False);h1,_,_=raster(cam(b),F,cam.size,one_sided=False);v0=clay(a,F,h0,cam);v1=clay(b,F,h1,cam)
  _,ch=changed_face(a,b,F);gained=setof(labels[name][idx])-setof(labels[name][0]);hit=np.zeros(len(F),bool)
  if gained:hit[np.unique(np.asarray(sorted(gained),int))]=True
  change=(h1>=0)&ch[np.maximum(h1,0)];new=(h1>=0)&hit[np.maximum(h1,0)]
  u=v1.copy();v=v1.copy();u[change]=np.rint(.35*u[change]+.65*np.array([250,180,38])).astype(np.uint8);v[new]=np.rint(.35*v[new]+.65*np.array([229,65,52])).astype(np.uint8)
  y=76+k*rowh;d.text((8,y),f"{name} | source gained {r['sourceCanonicalGained']} / lost {r['sourceCanonicalLost']} | actual visible changed {int(change.sum())}px / new strict face {int(new.sum())}px",font=font(14),fill='#263849')
  for j,x in enumerate((v0,v1,u,v)):im.paste(Image.fromarray(x).resize((n,n),Image.Resampling.LANCZOS),(8+j*(n+6),y+23))
  r['actualVisualWitness']={'sourceFirstIndex':0,'sourceChangedIndex':idx,'actualVisibleChangedFacePixels':int(change.sum()),'actualVisibleNewStrictFacePixels':int(new.sum()),'scope':'Actual native source visible winners only; hidden contacts not drawn, not all candidate geometry or rendered motion.'}
 p=out/'actual-source-contact-witness.jpg';im.save(p,quality=92);return hf(p)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);subprocess.run(['sha256sum','-c','source-snapshot.sha256'],cwd=D,check=True);q=json.loads((D/'source-qualification.json').read_text());assert q['qualificationOnlyNoAB']and not q['allBlocksQualified']
 assert q['actualSourceCases']['SickBlink']['sourceQualified'] and all(not q['actualSourceCases'][k]['sourceQualified']for k in ('WillowBlink','WillowSmile'))
 data={k:load_block(k,v)for k,v in q['actualSourceCases'].items()};out=D/'evaluated';out.mkdir(exist_ok=False);priv=out/'private-results';priv.mkdir();results={};labels={};begin=time.monotonic()
 for name,row in q['actualSourceCases'].items():
  F,ps=data[name];actual={}
  for a in ORDER[name]:
   print(name,'start',a,flush=True);pairs,deg,rr,seconds,init=arm(a,F,ps,row['states']);actual[a]=(pairs,deg,rr,seconds,init)
   fd=priv/name/a;fd.mkdir(parents=True,exist_ok=False)
   for i,(p,d,r)in enumerate(zip(pairs,deg,rr)):
    pp=fd/f'pairs-{i:02d}.npy';dd=fd/f'deg-{i:02d}.npy';np.save(pp,p,allow_pickle=False);np.save(dd,d,allow_pickle=False);r['pairsFileSHA']=hf(pp);r['degenerateFileSHA']=hf(dd)
   print(name,a,'total algorithm seconds',seconds,'actual source frames',len(rr),flush=True)
  A,B=actual['A'],actual['B'];labels[name]=A[0];same=[];canon={};novels=[]
  for i,(x,y,dx,dy)in enumerate(zip(A[0],B[0],A[1],B[1])):
   meta=row['states'][i];same.append(bool(np.array_equal(x,y)and np.array_equal(dx,dy)));assert len(dx)==len(dy)==meta['sourceRawNativeDegenerateCount']
   if i:
    c=meta['bitChangedT'];assert B[2][i]['changedT']==c and B[2][i]['changedV']==meta['bitChangedV']
    old=setof(A[0][i-1]);cur=setof(x);novels.append({'sourceIndex':i,'originalStrictGained':len(cur-old),'originalStrictLost':len(old-cur),'incrementalGainedExact':setof(y)-setof(B[0][i-1])==cur-old,'incrementalLostExact':setof(B[0][i-1])-setof(y)==old-cur})
   if str(i)in row['actualCanonicalSourceWitnesses']:
    r0=row['actualCanonicalSourceWitnesses'][str(i)];f=D/'source-private'/name/f'canonical-{i:02d}.npy';assert hf(f)==r0['actualCanonicalPairFileSHA'];z=np.load(f,allow_pickle=False)
    canon[str(i)]={'actualSourceCanonicalSHA':ah(z),'canonicalExactA':bool(np.array_equal(z,x)),'canonicalExactB':bool(np.array_equal(z,y))}
  ra={a:{'frames':a0[2],'totalAlgorithmSeconds':a0[3],'setupCacheSeconds':a0[4],'firstFullAlgorithmSeconds':a0[2][0]['seconds'],'subsequentTotalSeconds':sum(z['seconds']for z in a0[2][1:]),'actualRawNeighborOccurrences':sum(v['rawNeighborOccurrences']for v in a0[2]),'actualExactRecomputeCalls':sum(v['originalStrictPredicateCalls']for v in a0[2])} for a,a0 in actual.items()}
  inc=ra['B'];base=ra['A'];ratio=inc['totalAlgorithmSeconds']/base['totalAlgorithmSeconds'];sig=name=='SickBlink'
  gg={'allActualNativePairAndDegIdentityEachFrameExact':all(same),'allFixedSourceCanonicalWitnessesExact':all(z['canonicalExactA']and z['canonicalExactB']for z in canon.values()),'allActualNativeGainedLostIdentityExact':all(z['incrementalGainedExact']and z['incrementalLostExact']for z in novels),'actualSensitiveSourceChallengePresentOrDeclaredControl':(sum(z['originalStrictGained'] for z in novels)>0 and sum(z['originalStrictLost']for z in novels)>0)if sig else True,'perBlockTimeNoninferiorWithin10Percent':ratio<=1.10}
  results[name]={'sourceSensitivity':'sensitive actual known original contact-changing source'if sig else 'clean fixed canonical witnesses: performance/parity control, not independent novel/lost challenge','actualNativeSourceVT':row['actualNativeVT'],'sourceCanonicalGained':row['actualCanonicalSourceGainedPairs'],'sourceCanonicalLost':row['actualCanonicalSourceLostPairs'],'actualFixedCanonicalChecks':canon,'allActualSourceTransitionNovelLoss':novels,'exactFrameCount':sum(same),'framesCompared':len(same),'A':base,'B':inc,'timeRatio':ratio,'gates':gg,'pass':all(gg.values())}
  print(name,'exact',sum(same),len(same),'time ratio',ratio,'source actual temporal gained/lost occurrences',sum(z['originalStrictGained']for z in novels),sum(z['originalStrictLost']for z in novels),flush=True)
 # All numerical work/timing done before visual reporting.
 timing={a:sum(r[a]['totalAlgorithmSeconds']for r in results.values())for a in ('A','B')};ratio=timing['B']/timing['A'];gates={'allActual25NativeFrameIdentityExact':sum(r['exactFrameCount']for r in results.values())==25,'allSixCanonicalPoseWitnessExact':sum(z['canonicalExactA']and z['canonicalExactB']for r in results.values()for z in r['actualFixedCanonicalChecks'].values())==6,'allSourceBlockGates':all(r['pass']for r in results.values()),'aggregateTimeGainAtLeast20Percent':ratio<=.80}
 # Verify no raw source snapshot modified while computing actual compare.
 subprocess.run(['sha256sum','-c','source-snapshot.sha256'],cwd=D,check=True)
 board=report_images(out,results,data,labels)
 rr={'sourceQualificationSHA':hf(D/'source-qualification.json'),'protocolSHA':hf(D/'protocol.md'),'sourceSnapshotsSHA':hf(D/'source-snapshot.sha256'),'actualCases':results,'actualTimedTotalsS':timing,'actualAggregateTimeRatio':ratio,'actualAggregateGates':gates,'pass':all(gates.values()),'actualSourceBoardSHA':board,'elapsedWholeCompareAndReportingS':time.monotonic()-begin,'scope':'Exact known-original native sample contact calculation, raw original face IDs unchanged, source geometry immutable. Single descriptive timed A/B block each, full initial computation and change detection/cache included; actual pose decode/source file load excluded both. No continuous swept, coplanar/tangent/physical safety or default claim.'}
 wr(out/'result.json',rr);print('actual result',hf(out/'result.json'),timing,ratio,gates,flush=True)
if __name__=='__main__':main()
