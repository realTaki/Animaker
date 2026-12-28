"""Q1 real-known mesh RGB-template diagnostic and actual paired AI sheet.
Only read source RGB/masks; no source mesh or role geometry fitting.
"""
from observe import *
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
import io
LIB=json.load(open(D/'library-observations.json'));ANGLES=np.array(sorted(map(float,LIB)));OO={float(k):v for k,v in LIB.items()};H=LIB['0']['frontalHeight'];FKEYS=['pupil','brow']
assert len(LIB)==31 and not set([-55,-15,15,55])&set(ANGLES)
GRID=np.arange(-90,90.0001,.5)
def desc(o):return dict(rows=o['profile'],features={k:[x['normalized']for x in o['features'][k]]for k in FKEYS})
def interpolate(a):
 if a in OO:return desc(OO[a])
 k=np.searchsorted(ANGLES,a);lo,hi=ANGLES[k-1],ANGLES[k];alpha=(a-lo)/(hi-lo);p=OO[lo];q=OO[hi];rows=[]
 for x,y in zip(p['profile'],q['profile']):
  if x is not None and y is not None:rows.append((np.array(x)*(1-alpha)+np.array(y)*alpha).tolist())
  else:rows.append(x if alpha<.5 else y)
 features={}
 for kind in FKEYS:
  x=[v['normalized']for v in p['features'][kind]];y=[v['normalized']for v in q['features'][kind]]
  features[kind]= (np.array(x)*(1-alpha)+np.array(y)*alpha).tolist() if len(x)==len(y)and len(x)>0 else x if alpha<.5 else y
 return dict(rows=rows,features=features)
T=[interpolate(a)for a in GRID]
def ss(p,q):
 e=[];n=0
 for x,y in zip(p['rows'],q['rows']):
  if x is not None and y is not None:e.extend(np.abs(np.array(x)-y));n+=2
  elif (x is None)!=(y is None):e.extend([.07,.07])
 return float(np.mean(e)*H),n
def valid_feature(q):return all(len(q['features'][k])for k in FKEYS)
def match(p,q):
 if not valid_feature(p) or not valid_feature(q):return None
 err=[];w=np.array([1.,.8,.4,.4])
 for k in FKEYS:
  A=np.array(p['features'][k]);B=np.array(q['features'][k]);d=np.linalg.norm((A[:,None,:]-B[None,:,:])*w,axis=2);a,b=linear_sum_assignment(d);missing=abs(len(A)-len(B));e=(d[a,b].sum()+.05*missing)/max(len(A),len(B));err.append(e)
 return float(np.mean(err)*H)
def evaluate(o):
 d=desc(o);md=np.array([ss(d,t)[0]for t in T]);fd=np.array([float('inf')if match(d,t)is None else match(d,t)for t in T]);jd=(md+fd)*.5
 def minscore(s):
  if not np.isfinite(s).any():return None
  ix=int(np.argmin(s));near=GRID[s<=s[ix]+1.];full=near.tolist()
  return dict(yaw=float(GRID[ix]),scoreRawPx=float(s[ix]),nearYawMin=float(near.min()),nearYawMax=float(near.max()),ambiguous=bool(np.max(abs(near-GRID[ix]))>=20.),profileNear=full)
 p=dict(mask=minscore(md),feature=minscore(fd),joint=minscore(jd),featureAvailable=valid_feature(d))
 p['curves']={'angles':GRID.tolist(),'maskRawPx':md.tolist(),'featureRawPx':[float(v)if np.isfinite(v)else None for v in fd],'jointRawPx':[float(v)if np.isfinite(v)else None for v in jd]}
 if p['feature'] is None:p['gaps']=None;p['jointGate']=False
 else:
  gap=abs(p['mask']['yaw']-p['feature']['yaw']);p['gaps']=gap;j=int(np.argmin(jd));p['jointAtMaskResidualRawPx']=float(md[j]);p['jointAtFeatureResidualRawPx']=float(fd[j]);p['jointGate']=not any([gap>10,md[j]>.03*H,fd[j]>.03*H,p['mask']['ambiguous'],p['feature']['ambiguous'],p['joint']['ambiguous']])
 return p
def held_features(im,p):
 o,m=observe(im,H);truth=np.asarray(Image.open(p['mask']))>0;o['maskIoU']=float((m&truth).sum()/max(1,(m|truth).sum()))
 if 'part'in p:lab=np.asarray(Image.open(p['part']))
 else:
  z=np.load(p['visible']);lab=z['semantic_part']
 for nm,k in [('pupil',5),('brow',3)]:
  o[nm+'CenterActualLabel']=[int(lab[int(round(f['y'])),int(round(f['x']))])for f in o['features'][nm]]
  o[nm+'ActualVisibleLabelPixelCount']=int((lab==k).sum())
 return o,m
base=source();results={};captures={}
for split in ['validation','held']:
 results[split]={}
 for k,p in base.items():
  if p['role']!=split:continue
  im=actual_image(p);o,m=held_features(im,p);ev=evaluate(o);ev['truthYaw']=p['truth'];ev['observations']=o;ev['trueAngleErrors']={kind:abs(ev[kind]['yaw']-p['truth'])if ev[kind] else None for kind in ['mask','feature','joint']};results[split][k]=ev;captures[k]=(im,o)
 print(split,[(k,r['trueAngleErrors'],r['jointGate'],r['gaps'])for k,r in results[split].items()],flush=True)
def metric(rr,k,gate=False):
 o=[r['trueAngleErrors'][k]for r in rr.values()if r['trueAngleErrors'][k] is not None and (not gate or r['jointGate'])]
 return dict(n=len(o),total=len(rr),mean=float(np.mean(o)),max=float(np.max(o)),median=float(np.median(o)))if o else dict(n=0,total=len(rr),mean=None,max=None,median=None)
summ={split:{k:metric(r,k)for k in ['mask','feature','joint']}for split,r in results.items()}
for split,rr in results.items():summ[split]['jointGatePass']=metric(rr,'joint',True)
q=summ['held']['jointGatePass'];actualFullGate=bool(q['n']==len(results['held']) and q['mean'] is not None and q['mean']<=3.5 and q['max']<=7.5)
print('actual summary',json.dumps(summ),'all held joint coverage and error gate',actualFullGate,flush=True)
# Existing actual generated reference from same known source anchor. No new
# output or raw source image export. Rear panels not observed geometry.
ai_path=G/'face-shell-eight-view-ai.png';b=ai_path.read_bytes();expect='c499edaa3e95936c402fca1e0a6c2ec69d36e482d24d82aa61e32766bcc9cf16';assert hashlib.sha256(b).hexdigest()==expect;sheet=Image.open(ai_path).convert('RGB');W,HH=sheet.size
def tile(i):c=i%4;r=i//4;return sheet.crop((round(c*W/4),round(r*HH/2),round((c+1)*W/4),round((r+1)*HH/2)))
fm=mask_image(tile(0));bbox=bounds(fm);AH=bbox[3]-bbox[1]+1;ai={}
for i,nom in enumerate([0,45,90,135,180,225,270,315]):
 qnom=nom if nom<=180 else nom-360
 if abs(qnom)>90:
  ai[str(i)]=dict(nominalYaw=qnom,supported=False,reason='AI rear interior/back thickness inferred; actual source open one-sided shell, no valid matching complete rear shape and yaw-only template support is limited to front/profile.');continue
 im=tile(i);o,m=observe(im,AH);e=evaluate(o);e.update(nominalYaw=qnom,supported=True,observations=o,actualKnownCalibrationGate=actualFullGate,nominalNotTruth=True)
 index=int(np.argmin(abs(GRID-qnom)));e['sameNominalMaskResidualRawPx']=e['curves']['maskRawPx'][index];e['nominalVsEstimated']={k:None if e[k] is None else e[k]['yaw']-qnom for k in ['mask','feature','joint']}
 # Even if independent observation criteria agree, the source camera isn't
 # known on generated art. Do not promote a recovered camera as truth.
 e['disposition']='diagnostic plausible-but-unverified'if actualFullGate and e['jointGate']else 'abstain: actual held method/observation conflict or missing/ambiguous cues'
 ai[str(i)]=e
 print('AI',i,qnom,'estimate',[e[k]['yaw']if e[k]else None for k in ['mask','feature','joint']],'residual',e.get('jointAtMaskResidualRawPx'),e.get('jointAtFeatureResidualRawPx'),'gap',e['gaps'],'gate',e['jointGate'],e['disposition'],flush=True)
report=dict(scope='Real existing private HJT actual known-source RGB library and actual paired ImageGen sheet. Upright known camera truth for real held only. Generated nominal not camera truth. No source geometry used for fitting, no role alterations or new images. One source asset seen previously, independent within this exact template-fit split.',sourcePoseReceiptSHA=hashlib.sha256((S/'camera-and-source-receipt.json').read_bytes()).hexdigest(),denseSourceReceiptSHA=hashlib.sha256((S/'dense_face_bare_chain/dense-camera-receipt.json').read_bytes()).hexdigest(),preHeldFreezeSHA=hashlib.sha256((D/'pre-held-observation-freeze.json').read_bytes()).hexdigest(),libraryAngles=ANGLES.tolist(),actualSourceFrontalHeightRawPx=H,generatedSheetSHA=expect,generatedFrontalHeightRawPx=AH,actualHeldFullGate=actualFullGate,actualSummary=summ,actualResults=results,generatedResults=ai)
(D/'actual-and-generated-camera-receipt.json').write_text(json.dumps(report,separators=(',',':'),allow_nan=False))
# Rendering of already-written results lives in board_only.py. No observations changed.
