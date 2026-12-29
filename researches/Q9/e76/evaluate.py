"""After joint candidate freeze: actual source held scenes, exact native lineage and actual masks/contact."""
from source import *
from build import lock
from render_views import Camera,raster,clay
from scipy.spatial import cKDTree
from PIL import Image
import math,time,itertools
C=cfg();L=J(D/'qualification.json');G=J(D/'gates.json')
def pointtri(q,T):
 a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;w=q-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);we=np.einsum('ij,ij->i',w,e);wf=np.einsum('ij,ij->i',w,f);den=ee*ff-ef*ef;valid=den>1e-28
 u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(den),where=valid);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(den),where=valid);inside=valid&(u>=0)&(v>=0)&(u+v<=1);r=w-u[:,None]*e-v[:,None]*f;dist=np.where(inside,np.einsum('ij,ij->i',r,r),np.inf)
 for x,y in [(a,b),(b,c),(c,a)]:
  h=y-x;z=q-x;norm=np.einsum('ij,ij->i',h,h);w=np.divide(np.einsum('ij,ij->i',z,h),norm,out=np.zeros_like(norm),where=norm>1e-28);r=z-np.clip(w,0,1)[:,None]*h;dist=np.minimum(dist,np.einsum('ij,ij->i',r,r))
 return float(dist.min())
class Near:
 def __init__(self,P,F):
  self.T=P[F];self.C=self.T.mean(1);self.R=float(np.linalg.norm(self.T-self.C[:,None,:],axis=2).max());self.tree=cKDTree(self.C)
 def query(self,Q):
  nn=self.tree.query(Q,k=min(8,len(self.C)))[1];out=[]
  for q,ix in zip(Q,nn):
   b=math.sqrt(pointtri(q,self.T[ix]));ids=self.tree.query_ball_point(q,b+self.R+1e-12);assert ids;out.append(math.sqrt(pointtri(q,self.T[ids])))
  return np.asarray(out)*1000
def sample(P,F,n,seed):
 rng=np.random.default_rng(seed);tri=P[F];a=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);assert np.sum(a)>0
 i=rng.choice(len(F),n,p=a/a.sum());u=np.sqrt(rng.random(n));v=rng.random(n);w=np.c_[1-u,u*(1-v),u*v]
 return np.einsum('ni,nij->nj',w,tri[i])
def stat(x):return {'RMSmm':float(np.sqrt(np.mean(x*x))),'P95mm':float(np.quantile(x,.95)),'maxSampleMm':float(x.max()),'sampleCount':len(x)}
def lineage(original,actual,z,support):
 sid=z['source_face_ids'];same=z['unchanged'];sv=[set(x)for x in support];out={}
 for name in sorted(set(original)|set(actual)):
  base=set(map(tuple,original.get(name,[])));p=actual.get(name,[]);by=defaultdict(set);counts=Counter()
  for x,y in base:by[y].add(x);by[x].add(y) if name=='self'else None
  for x,y in p:
   if name=='self':
    orig=tuple(sorted((int(sid[x]),int(sid[y]))));exact0=orig in base and same[x]and same[y];amb=any(by[z0]&sv[y]for z0 in sv[x])
   else:
    orig=(int(sid[x]),int(y));exact0=orig in base and same[x];amb=bool(by[y]&sv[x])
   typ='unchangedExact'if exact0 else 'ambiguousPossibleSourceSupport'if amb else 'unsupportedNew'
   counts[typ]+=1
  out[name]={'sourceOriginalCount':len(base),'candidateProperCount':len(p),'unchangedExact':counts['unchangedExact'],'ambiguousPossibleSourceSupport':counts['ambiguousPossibleSourceSupport'],'unsupportedNew':counts['unsupportedNew'],'countNonincrease':len(p)<=len(base)}
 return out
def pose_weights(m,c,s):
 n=s['node'];names=s['names'];w=np.zeros(len(names));node=m.doc['nodes'][n]
 a=node.get('weights',m.doc['meshes'][node['mesh']].get('weights',[]));w[:len(a)]=a
 if c['clip']:
  z=m._at_time(c['clip'],c['time']).get((n,'weights'))
  if z is not None:w[:]=z
 for k,v in c['morphs'].items():w[names.index(k)]=v
 return w
def raw_proof(m,g,s,z):
 n=s['node'];p=g.doc['meshes'][g.doc['nodes'][n]['mesh']]['primitives'][0];p0=s['prim'];used=z['used']
 assert bytes(g.file.bin[:len(m.file.bin)])==bytes(m.file.bin)
 for k,a in p0['attributes'].items():assert np.array_equal(raw(m,a)[used],raw(g,p['attributes'][k]))
 for j,t in enumerate(p0['targets']):
  for k,a in t.items():assert np.array_equal(raw(m,a)[used],raw(g,p['targets'][j][k]))
 assert np.array_equal(raw(g,p['indices']).reshape(-1,3),z['native_I'])
 import copy
 x=copy.deepcopy(g.doc);x['meshes'][x['nodes'][n]['mesh']]['primitives'][0]=p0;x['accessors']=x['accessors'][:len(m.doc['accessors'])];x['bufferViews']=x['bufferViews'][:len(m.doc['bufferViews'])];x['buffers']=m.doc['buffers'];assert x==m.doc
 assert np.isin(np.flatnonzero(s['locked']),used).all()
 return True
def viz(P,F,cam,hit):
 img=clay(P,F,hit,cam)
 # Actual isolated CPU visible shape; overlay raw native triangle edges only.
 x=cam(P)
 from PIL import ImageDraw
 out=Image.fromarray(img);d=ImageDraw.Draw(out)
 for i,j in np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0):
  xi,yi,zi=x[i];xj,yj,zj=x[j];mx=int((xi+xj)*.5);my=int((yi+yj)*.5)
  if 0<=mx<cam.size[1]and 0<=my<cam.size[0]and hit[my,mx]>=0:
   # Board labels this actual projected x-ray line overlay (hidden lines may be shown).
   d.line((xi,yi,xj,yj),fill=(83,110,119),width=1)
 return img,np.asarray(out)
if __name__=='__main__':
 for n in ('prereg.sha256','selection-freeze.sha256','candidate-freeze.sha256'):lock(n)
 m,s=source();arms={'T':m,'A':PosedGLB(D/'candidates/A.glb'),'B':PosedGLB(D/'candidates/B.glb')};maps={a:np.load(D/'private-lineage'/f'{a}.npz')for a in 'AB'};support={a:J(D/'private-lineage'/f'{a}.json')['perCandidateFaceOriginalSupport']for a in 'AB'}
 assert all(raw_proof(m,arms[a],s,maps[a])for a in 'AB')
 for a in 'AB':assert len(maps[a]['native_I'])==C['targetTriangles']
 O=D/'private-evaluation';O.mkdir(exist_ok=False);rows=[];stock=[];t0=time.perf_counter();allcases=C['development']+C['held']
 raw_source=s['P'];raw_f=s['F'];raw_near=Near(raw_source,raw_f);raw_q=sample(raw_source,raw_f,G['samplesPerDirection'],G['sampleSeed']-1);raw_b={}
 for a in 'AB':
  z=maps[a];p=raw_source[z['used']];f=z['native_I'];n=Near(p,f);v=sample(p,f,G['samplesPerDirection'],G['sampleSeed']+9999)
  raw_b[a]={'actualRawBindSourceRelativeSymmetric':stat(np.r_[n.query(raw_q),raw_near.query(v)]),'actualRawBindTopology':topo(p,f)[0]}
 for i,c in enumerate(allcases):
  isheld=i>=len(C['development'])
  original,all0=native(m,c);T=original.points;F=s['F'];assert np.array_equal(original.triangles,F);n0=Near(T,F)
  # actual native head source target activation; only evaluator after both frozen.
  w=pose_weights(m,c,s);d0=np.einsum('i,ivj->vj',w,s['M']);active0=np.linalg.norm(d0,axis=1)*1000>1.;activeFaces=active0[F].any(1);activeN=int(activeFaces.sum())
  Q=sample(T,F,G['samplesPerDirection'],G['sampleSeed']+i);QA=sample(T,F[activeFaces],G['samplesPerDirection'],G['sampleSeed']+100+i)if activeN else None
  camcenter=(T.min(0)+T.max(0))*.5;span=max(.40,float(np.ptp(T,axis=0).max()*1.2));cams=[Camera(camcenter,span,y,p,(C['isolatedMaskResolution'],)*2)for y,p in zip(C['cameraYaw'],C['cameraPitch'])]
  tm=[raster(cam(T),F,cam.size,False)[0]for cam in cams]
  if not isheld:
   q0=L['actualOriginalDevShapeDataRows'][i];p0=D/'private-development'/f'{c["id"]}-proper.json';assert q0['actualState']==c and q0['actualNativeOriginalWorldSHA256']==digest(T) and S(p0)==q0['actualPrivateOriginalContactIDsSHA256']
   original_pairs=J(p0);ctx=q0['actualTestedContextOwnerAndOriginalFaceCounts'];source_contact_time=q0['actualContactWallSeconds'];source_reused=True
  else:
   original_pairs,ctx,source_contact_time=contacts(T,F,all0,C['sourceName']);source_reused=False
  rawpairs={'source':original_pairs};result={'id':c['id'],'actualCase':c,'held':isheld,'actualNativeSourceMorphWeights':dict(zip(s['names'],w.tolist())),'actualSourceActiveVertexCount':int(active0.sum()),'actualSourceActiveFaceCount':activeN,'actualSourceTopology':topo(T,F)[0],'actualSourceProperByOwner':{k:len(v)for k,v in original_pairs.items()},'actualSourceContactBBoxContextRoster':ctx,'actualSourceContactWallSeconds':source_contact_time,'actualSourceDevStoredContactReused':source_reused,'actualIsolatedCameras':[x.describe()for x in cams],'arms':{}}
  ims={};maps0={};direct0={};source_parts={p.name:p for p in all0};assert len(source_parts)==len(all0)==215
  stockcase={**c,'role':'Willow','target':camcenter.tolist(),'span':max(.44,span*1.16),'yaw':C['cameraYaw'][i%5],'pitch':C['cameraPitch'][i%5]};stock.append(stockcase)
  for a,g in arms.items():
   if a=='T':h=original;parts=all0;P=T;FI=F;mask0=tm
   else:
    h,parts=native(g,c);P=h.points;z=maps[a];FI=z['native_I'];assert np.array_equal(h.triangles,FI)and np.array_equal(P,T[z['used']])
    assert len(parts)==len(all0) and all(p.name in source_parts and np.array_equal(p.points,source_parts[p.name].points)and np.array_equal(p.triangles,source_parts[p.name].triangles)for p in parts if p.name!=C['sourceName'])
    near=Near(P,FI);v=sample(P,FI,G['samplesPerDirection'],G['sampleSeed']+10000+i);sy=np.r_[near.query(Q),n0.query(v)];act=stat(near.query(QA)) if QA is not None else None
    mask0=[raster(cam(P),FI,cam.size,False)[0]for cam in cams];ious=[float(((x>=0)&(y>=0)).sum()/((x>=0)|(y>=0)).sum())for x,y in zip(tm,mask0)]
    pairs,tested,cost=contacts(P,FI,parts,C['sourceName']);rawpairs[a]=pairs;cc=lineage(original_pairs,pairs,z,support[a]);tt=topo(P,FI)[0]
    result['arms'][a]={'actualNativeRetainedAllRowsExact':True,'actualOriginalOtherNativeOwnersPIExact':True,'actualSelectedTopology':tt,'wholeSurfaceSymmetric':stat(sy),'activeActualSourceToCandidate':act,'minActualSourceIsolatedMaskIoU':min(ious),'actualSourceIsolatedMaskIoU':ious,'actualProperByOriginalOwner':cc,'actualStrictSelfProperCount':len(pairs['self']),'actualUnresolvedAmbiguousPairs':sum(x['ambiguousPossibleSourceSupport']for x in cc.values()),'actualUnsupportedNewPairs':sum(x['unsupportedNew']for x in cc.values()),'actualExactUnchangedContactPairCount':sum(x['unchangedExact']for x in cc.values()),'actualAllOwnerCountNonincrease':all(x['countNonincrease']for x in cc.values()),'actualContactPairCount':sum(len(v)for v in pairs.values()),'actualContactWallSeconds':cost,'actualContextTestedRoster':tested}
   maps0[a]=P;ims[a+'mask']=np.stack([x>=0 for x in mask0])
   # Save actual front and oblique clay and raw x-ray projected line board samples
   img,wire=viz(P,FI,cams[1],mask0[1]);ims[a+'clay']=img;ims[a+'wire']=wire
   world=np.vstack([p.points for p in parts]).astype('<f8');direct0[a]={'sha256':digest(world),'nativeV':len(world)};f0=O/f'{c["id"]}-{a}-full.npy';np.save(f0,world);direct0[a]['privateSHA256']=S(f0)
  pf=O/f'{c["id"]}-contacts.json';dump(pf,rawpairs);result['actualPrivateOriginalCandidateContactsSHA256']=S(pf);iz=O/f'{c["id"]}-visual.npz';np.savez_compressed(iz,**ims);result['actualPrivateVisualSHA256']=S(iz);result['actualDirectWorldRows']=direct0
  rows.append(result);print(c['id'],'active',activeN,'source proper',sum(len(v)for v in original_pairs.values()),[(a,round(result['arms'][a]['wholeSurfaceSymmetric']['RMSmm'],4),result['arms'][a]['activeActualSourceToCandidate'],result['arms'][a]['actualUnsupportedNewPairs'],result['arms'][a]['actualUnresolvedAmbiguousPairs'],round(result['arms'][a]['minActualSourceIsolatedMaskIoU'],5))for a in 'AB'],flush=True)
 dump(D/'native-evaluation.json',{'scope':'Actual full native original and frozen A/B geometry and strict source-relative contacts at three development and seven held actual states; source active face local original morph displacement >1mm; deterministic area samples with exact nearest triangle bounded search, not continuous/whole art; unresolved candidate modified-facet source support is ambiguous and fails strict. Actual isolated head masks and clay/x-ray projected wire, all other owners exact.','rows':rows,'actualRawBindRelativeGeometry':raw_b,'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualNativeEvaluationWallSeconds':time.perf_counter()-t0})
 dump(D/'render-config.json',{'fineResolution':360,'cases':stock,'qualityOrder':['Willow-T','Willow-A','Willow-B'],'assets':{f'Willow-{a}':str(SRC if a=='T'else D/'candidates'/f'{a}.glb')for a in 'TAB'}})
