"""Acquisition only: privately hold actual author endpoint identity/geometry and source layer qualifier; publish ordinary RGB."""
from alpha_model import *
m=Head();assert not(D/'truth-private/target-lock.json').exists()
def qualify(f,ref,n,mincue):
 q=roi(ref,n)[0];ma=np.max(abs(ref.astype(np.int16)-f['base'].astype(np.int16)),axis=2)>=4
 yy,xx=np.nonzero(np.any(ref!=240,axis=2));dim=ref.shape[0];st=f['stats'];ok=len(xx)>0 and min(xx.min(),yy.min())>=2 and max(xx.max(),yy.max())<=dim-3
 good=ma.sum()>=mincue and q.sum()>=mincue and st['actualPartialAlphaFragments']>=mincue and st['actualDistinctComponentDepthTieCount']==0 and st['actualMaximumLayerCount']<=8 and ok
 return {'sourceActualMaterialCuePixels':int(ma.sum()),'sourceActualRGBChangePixels':int(q.sum()),'sourceActualLayerStats':st,'actualCropSupport':bool(ok),'sourceQualified':bool(good)}
neutral={}
for y in TRAIN:
 f=m.fragments(m.P,y,256);n=composite_ref(f);p=D/f'observations/neutral-{y:+d}.png';neutral[str(y)]={'rgbSHA':save_rgb(p,n),'file':p.name}
schedule=(('t1','Option_Shadow1'),('t2','Option_tear'),('t3','Option_Cheek2'))
cases={};truth={}
for cid,k in schedule:
 P=m.points(k,1);p=D/f'truth-private/{cid}-P.npy';np.save(p,P);rs=[];q=[]
 for y in TRAIN:
  n=np.asarray(Image.open(D/('observations/'+neutral[str(y)]['file'])).convert('RGB'));f=m.fragments(P,y,256);rgb=composite_ref(f);qual=qualify(f,rgb,n,100);q.append(qual)
  p1=D/f'observations/{cid}-{y:+d}.png';rs.append({'yaw':y,'rgbSHA':save_rgb(p1,rgb),'file':p1.name,'qualified':qual['sourceQualified']})
 truth[cid]={'sourceActualAuthorKey':k,'sourceTrueStrength':1.,'sourceActualTargetPSHA':sha(p),'trainSourceQualification':q}
 cases[cid]={'views':rs,'qualified':all(z['qualified']for z in rs)}
save_json(D/'truth-private/target-lock.json',truth);save_json(D/'observations/observation-lock.json',{'protocolSHA':sha(D/'protocol.md'),'sourceNativeFBXSHA':m.FBXSHA,'sourceNativeAtlasSHA':m.atlasSHA,'sourceActualPrivateTargetLockSHA':sha(D/'truth-private/target-lock.json'),'neutral':neutral,'cases':cases})
print('Actual source case qualification (private source evidence, not fitter input):')
for k,v in truth.items():print(k,v['sourceActualAuthorKey'],v['trainSourceQualification'])
print('observation lock',sha(D/'observations/observation-lock.json'),'eligible',sum(z['qualified']for z in cases.values()))
