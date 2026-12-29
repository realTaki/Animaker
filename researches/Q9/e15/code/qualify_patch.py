from pathlib import Path
import os
import sys,json,collections
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(os.environ['ANIMAKE_HEAD_OPT_HELPERS']).resolve(strict=True)));sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO']).resolve(strict=True)/'base/qa'))
from opt_head import load,components
from render_views import Camera,raster,clay
D=Path(__file__).parent;g=load('Sick')['g'];P0,T0=g['P'],g['T'];cs=components(P0,g['F']);f=np.repeat(np.arange(len(g['F'])),[len(x)-2 for x in g['F']]);e=np.isin(f,cs[7]['rawFaceIndices']);idx=np.unique(T0[e]);V=P0[idx];F=np.searchsorted(idx,T0[e]);cam=Camera([.0684,1.149,.026],.048,90,0,(360,360));Q=cam(V);uv=Q[:,:2];hit,_,dep=raster(Q,F,cam.size,one_sided=False)
tri=V[F];N=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);A=np.linalg.norm(N,axis=1);N/=np.maximum(A[:,None],1e-30);c=uv[F].mean(1);counts=np.bincount(hit[hit>=0],minlength=len(F))
edge=collections.defaultdict(list)
for i,t in enumerate(F):
 for u,v in zip(t,np.roll(t,-1)):edge[tuple(sorted((int(u),int(v))))].append(i)
adj=collections.defaultdict(set)
for t in edge.values():
 if len(t)==2:adj[t[0]].add(t[1]);adj[t[1]].add(t[0])
def comp(ok):
 seen=set();out=[]
 for i in np.flatnonzero(ok):
  if i in seen:continue
  stack=[int(i)];seen.add(int(i));part=[]
  while stack:
   j=stack.pop();part.append(j)
   for k in adj[j]:
    if ok[k]and k not in seen:seen.add(k);stack.append(k)
  out.append(part)
 return sorted(out,key=len,reverse=True)
def boundary(ix):
 cnt=collections.Counter(tuple(sorted((int(u),int(v))))for t in F[ix]for u,v in zip(t,np.roll(t,-1)));be=[k for k,v in cnt.items()if v==1];bd=collections.defaultdict(list)
 for a,b in be:bd[a].append(b);bd[b].append(a)
 if not bd or any(len(x)!=2 for x in bd.values()):return [],None
 loops=[];remain=set(bd)
 while remain:
  start=min(remain);l=[start]
  while True:
   n=next(x for x in bd[l[-1]]if len(l)==1 or x!=l[-2])
   if n==start:break
   if n in l:return[],None
   l.append(n)
  remain-=set(l);loops.append(l)
 return loops,cnt
def polyclip(poly,t):
 # convex triangle clip. Both orientations handled in actual image coords.
 t=np.asarray(t);sign=np.sign(np.cross(t[1]-t[0],t[2]-t[0]))
 for a,b in zip(t,np.roll(t,-1,axis=0)):
  if not len(poly):break
  out=[]
  for p,q in zip(poly,np.roll(poly,-1,axis=0)):
   x=sign*np.cross(b-a,p-a);y=sign*np.cross(b-a,q-a)
   if x>=-1e-9:out.append(p)
   if (x>=-1e-9)!=(y>=-1e-9):out.append(p+(x/(x-y))*(q-p))
  poly=np.array(out)
 return poly
def overlap_pair(i,j):
 a=uv[F[i]];b=uv[F[j]]
 if (np.minimum(a.max(0),b.max(0))-np.maximum(a.min(0),b.min(0))<=1e-8).any():return False
 # same boundary edge is safe only if triangles lie on opposite sides.
 p=polyclip(a,b)
 return len(p)>=3 and abs(np.cross(p,np.roll(p,-1,axis=0)).sum())*.5>1e-5
def report(ix):
 loop,cnt=boundary(ix);ov=0
 for k,i in enumerate(ix):
  for j in ix[k+1:]:
   if overlap_pair(i,j):ov+=1
 return {'T':len(ix),'V':len(np.unique(F[ix])),'boundaryLoops':[len(l)for l in loop],'overlapPairs':ov,'nXMin':float(N[ix,0].min()),'nXMedian':float(np.median(N[ix,0])),'xRangeMm':float(np.ptp(tri[ix,:,0])*1000)}
# Source-only candidate graph ROI fixed by actual visual concha/antihelix coordinates.
ok=(c[:,0]>=140)&(c[:,0]<=287)&(c[:,1]>=80)&(c[:,1]<=255)&(N[:,0]>=.20)&(counts>=2)
ix=np.array(comp(ok)[0]);r=report(ix);print('ROI',r)
# A deterministic frontier grow disk if source visible ROI contains holes/nonlocal projection overlap.
if len(r['boundaryLoops'])!=1 or r['overlapPairs']>0:
 seed=int(np.flatnonzero(ok)[np.argmin(np.linalg.norm(c[ok]-[212,165],axis=1))]);accepted=[seed];used={seed};front=set(adj[seed])&set(np.flatnonzero(ok))
 while front:
  i=min(front,key=lambda x:float(np.linalg.norm(c[x]-[212,165])));front.remove(i)
  proposed=np.array(accepted+[i]);loops,_=boundary(proposed)
  if len(loops)!=1:continue
  if any(overlap_pair(i,j)for j in accepted):continue
  accepted.append(i);used.add(i);front|={j for j in adj[i]if ok[j]and j not in used};front-=(used)
 ix=np.array(accepted)
r=report(ix);print('qualified',r)
assert len(r['boundaryLoops'])==1 and r['overlapPairs']==0 and len(ix)>60 and r['xRangeMm']>2.
loop,_=boundary(ix);ring=np.array(loop[0]);assert not np.setdiff1d(np.intersect1d(np.unique(F[ix]),np.unique(np.delete(F,ix,axis=0))),ring).size
# source qualifier private; exact source geometry remains private, only actual boundary and
# native outside support will pass to the two fitters along with observed raster.
np.savez(D/'private-source-patch-roster.npz',triangleIDs=np.sort(ix),boundary=ring)
im=Image.fromarray(clay(V,F,hit,cam));d=ImageDraw.Draw(im)
d.line([tuple(uv[z])for z in [*ring,ring[0]]],fill='#ff7445',width=2)
for i in ix:d.line([tuple(uv[z])for z in [*F[i],F[i][0]]],fill='#8ebdb9',width=1)
im.save(D/'actual-organic-patch-qualification.png')
(D/'patch-qualification.json').write_text(json.dumps({'ROIActualPixelXY':[140,80,287,255],'sourcePatch':r,'outerInterfaceBoundaryV':len(ring),'sourcePrivateRosterSHA':__import__('hashlib').sha256((D/'private-source-patch-roster.npz').read_bytes()).hexdigest(),'scope':'source eligibility only: actual front-visible single-valued source patch, original outer interface known to both fits; no interior true geometry delivered'},indent=2)+'\n')
