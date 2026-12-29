"""Actual known source chronological poses. Fixed source schedule and original triangle IDs; no algorithmic candidate."""
from pathlib import Path
import sys,json,hashlib,numpy as np,os
D=Path(__file__).resolve().parent;R=Path('ANIMAKE_LOCAL_PATHS/e87/p001');sys.path[:0]=[str(R),str(R/'base/qa'),str(D/'deps')]
from base.qa.posed_glb import PosedGLB
from native_author_payload_source import source as original_author_source,clip_weights
from base.qa.radius_bucket_contacts import qualify_raw_f64
WILLOW=R/'dist/willow/willow-wardrobe.glb';WILLOW_SHA='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
PARTS=('Explicit low polygon head/0','Mouth inner lip rim/0','Mouth pink cavity/0','Mouth upper tooth band/0','White of eye 1/0','White of eye -1/0')
BLOCKS={'WillowBlink':{'source':'Willow','clip':'Natural blink','times':[0,.1,.25,.35,.44,.6,.85,1.0],'canonicalIndices':[0,4]},'WillowSmile':{'source':'Willow','clip':'Joyful smile','times':[0,.3,.6,.85,1.2,1.5,2.1,3.0],'canonicalIndices':[0,5]},'SickBlink':{'source':'Sick','clip':'Blink_Enable.anim','times':[0,2.8,3.057,3.207,3.547,4.05,5.603,8.931,9.0],'canonicalIndices':[0,3]}}
sha=lambda b:hashlib.sha256(b).hexdigest()
def ah(x):return sha(np.ascontiguousarray(x).tobytes())
def hf(p):return sha(Path(p).read_bytes())
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def arrays_digest(p,F):return {'P':ah(p),'T':ah(F)}
def changed_face(a,b,F):
 assert a.dtype==b.dtype==np.float64 and a.shape==b.shape
 u=np.any(np.ascontiguousarray(a).view(np.uint64)!=np.ascontiguousarray(b).view(np.uint64),axis=1)
 return u,u[F].any(1)
def willow(g,clip,t):
 parts=g.parts(only=PARTS,clip=clip,time=t);assert len(parts)==len(PARTS)and set(x.name for x in parts)==set(PARTS)
 by={x.name:x for x in parts};P=[];F=[];meta=[];nv=nt=0
 for k in PARTS:
  x=by[k];p=np.ascontiguousarray(x.points);f=np.ascontiguousarray(x.triangles);assert p.dtype==np.float64
  P.append(p);F.append(f+nv);meta.append({'originalPart':k,'firstRawV':nv,'rawV':len(p),'firstRawT':nt,'rawT':len(f),'originalPartLocalRawIndexSHA':ah(f)});nv+=len(p);nt+=len(f)
 return np.ascontiguousarray(np.vstack(P)),np.ascontiguousarray(np.vstack(F)),meta
def sick(s,clip,t):
 names=[r['name']for r in s['records']];w=clip_weights(s['clips'][clip]['curves'],t,names);p=s['P'].copy()
 for k,x in zip(names,w):
  if x!=0:p+=s['native']['shapes'][k]*x
 F=np.ascontiguousarray(s['T']);return np.ascontiguousarray(p),F,[{'originalPart':'Sick original native FBX Body','firstRawV':0,'rawV':len(p),'firstRawT':0,'rawT':len(F),'originalPartLocalRawIndexSHA':ah(F)}]
def source_blocks():
 assert hf(WILLOW)==WILLOW_SHA;w=PosedGLB(WILLOW);s=original_author_source('Sick')
 for k,b in BLOCKS.items():
  ts=b['times'];assert all(y>x for x,y in zip(ts,ts[1:]));meta=None;raw=[]
  if b['source']=='Willow':
   clip=w.clip(b['clip']);keys=w.clip_keys(b['clip']).tolist();dur=w.clip_length(b['clip']);assert all(x['target']['path']=='weights' for x in clip['channels'])and all(z.get('interpolation','LINEAR') in ('LINEAR','STEP')for z in clip['samplers'])
   src={'sourceSHA':WILLOW_SHA,'sourceClip':b['clip'],'clipDuration':dur,'nativeOriginalKnotTimes':keys,'nativeOriginalCurvePathCounts':{'weights':len(clip['channels'])},'scope':'Actual frozen user-owned role native GLB morph animation, selected manifest original physical head/optical/oral primitives, not all body; posed_glb native world decoder.'}
   fun=lambda t:willow(w,b['clip'],t)
  else:
   c=s['clips'][b['clip']];keys=sorted({x for z in c['curves'].values()for x in z['time']});dur=max(keys);assert c['sourceSHA']=='847d5b7f6ba9cda146984937adfaaa86c095093c6c1f09de0f439fcce82b8861'
   src={'sourceSHA':s['spec']['SHA'],'sourceArchiveSHA':s['spec']['archiveSHA'],'sourceClip':b['clip'],'sourceClipSHA':c['sourceSHA'],'clipDuration':dur,'nativeOriginalKnotTimes':keys,'nativeOriginalCurvePathCounts':{'weights':len(c['curves'])},'scope':'Actual original CC0 Sick source native Body, actual author serialized unweighted morph-curve math, prior source established native decoder, not Unity importer parity or captured motion.'}
   fun=lambda t:sick(s,b['clip'],t)
  assert ts[0]>=0 and ts[-1]<=dur
  for i,t in enumerate(ts):
   p,F,m=fun(t);qualify_raw_f64(p,F,np.ones(len(F),bool))
   if meta is None:meta=m;F0=F.copy()
   else:assert m==meta and np.array_equal(F,F0)
   raw.append(p)
  assert len(raw)==len(ts)
  yield k,b,src,meta,F0,raw
def degenerate(p,F):
 q=p[F];a=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1);return np.flatnonzero(a<=1e-14).astype(np.int64)
