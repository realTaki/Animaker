import numpy as np, scipy.sparse as sp,json,hashlib,importlib.util,sys,time
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra
from collections import defaultdict
from pathlib import Path
spec=importlib.util.spec_from_file_location('glb','pilot-glb.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);A=mod.Asset('study/baseline.glb')
from strict_crossing_gate import cross_exact
C=np.load('study/carrier-chart-target.npz');q=np.load('study/fair-input.npz');low=q['low'];P=q['P'];I=q['I'];S=sp.load_npz('study/cc1-linear.npz');source=json.load(open('tasks/pilot/profile/pilot-neutral-quads.json'));cfg=json.load(open('tasks/pilot/profile/pilot-malar-rest.json'))
world,J=A.world_mesh('Face');assert np.array_equal(I,J);x,y,z=low.T*1000
# This is a wide anterior component, rather than a low-order local small edit.
# Use original outward normals so old optical retraction cannot hide a front support.
eligible=(abs(x)<70)&(y>1468)&(y<1615)&(z>12)&(C['normal'][:,2]>.18)
pinned=set(np.flatnonzero(~eligible));pinned.update(cfg['neckAttachmentPins'])
for name,rings in source['loops'].items():
 for r in (rings[2:] if name.startswith('Orbit') else rings):pinned.update(r)
# No change to original mouth morphology support or its physical mesh attachment.
morph=A.arr(221);mh=np.any(abs(morph)>1e-9,axis=1)
pinned.update(S[mh].nonzero()[1])
# Exact actual CC1 inner ring and all immutable landmark rings, including edge points.
loops=json.load(open('study/rest-cage.json'))['loops']
innerHigh=set()
for name,rings in loops.items():
 for r in (rings[2:] if name.startswith('Orbit') else rings):innerHigh.update(r)
innerHigh=np.array(sorted(innerHigh)); pinned.update(S[innerHigh].nonzero()[1])
innerTri=np.isin(I,innerHigh).any(1)
highPotential=S[:,np.asarray(sorted(set(range(len(low)))-pinned))].getnnz(1)>0
headPotential=np.any(highPotential[I],axis=1)
# Fixed old true crossing triangles, plus all head triangles with near external optic vertices and original neck.
pigment={'Neutral_brow_1','Neutral_brow_2','Fine_raised_lid_crease','Fine_raised_lid_crease_1'}
parts=[];triOld=world[I];allHeadNear=np.zeros(len(world),bool);contact={}
worldLo=triOld[headPotential].min((0,1))-.014;worldHi=triOld[headPotential].max((0,1))+.014
for name in A.nodes:
 if name=='Face' or name in pigment:continue
 p,ii=A.world_mesh(name);t=p[ii]
 close=((t.max(1)>=worldLo)&(t.min(1)<=worldHi)).all(1)
 if not close.any():continue
 parts.append((name,t[close].copy()))
 # head side potential actual pairs, authored attachments stay exact even if intentionally intersecting.
 old=cross_exact(world,I,p,ii,selected_a=headPotential,selected_b=close)
 contact[name]=int(len(old))
 if len(old):
  # Existing crown/temporal root attachments remain exactly seated. The lower hair curtain and fringe are unchanged mesh but incidental old contacts may disappear.
  rows=old[:,0]
  if name=='Hair':rows=rows[(P[I[rows],1].max(1)>=1.565)]
  elif name not in ('Temporal_roots','Torso','Legs','Coat','Pistol','Neutral_nose_ink'):rows=rows[innerTri[rows]]
  if len(rows):pinned.update(S[np.unique(I[rows])].nonzero()[1])
 # Halo preserves existing local seat geometry, distinct from future directional clearance.
 nearP=np.unique(ii[close]);d=cKDTree(p[nearP]).query(world)[0]
 near=d<(0.0025 if name not in ('Hair','Temporal_roots','Torso','Legs','Coat','Pistol') else (.002 if name in ('Hair','Temporal_roots') else .004))
 if name=='Hair':near&=P[:,1]>=1.565
 elif name not in ('Temporal_roots','Torso','Legs','Coat','Pistol','Neutral_nose_ink'):near&=np.isin(np.arange(len(P)),innerHigh)
 allHeadNear|=near
 print(name,contact[name],'triangles',close.sum(),flush=True)
nearTri=allHeadNear[I].any(1)&headPotential
pinned.update(S[np.unique(I[nearTri])].nonzero()[1])
# True low graph metric, no XYZ dilation can cross into unrelated chart.
ed=set()
for f in source['faces']:
 for a,b in zip(f,np.roll(f,-1)):ed.add(tuple(sorted((a,b))))
ed=np.array(sorted(ed));weights=np.linalg.norm(low[ed[:,0]]-low[ed[:,1]],axis=1)*1000
G=sp.coo_matrix((np.tile(weights,2),(np.r_[ed[:,0],ed[:,1]],np.r_[ed[:,1],ed[:,0]])),shape=(len(low),len(low))).tocsr()
pins=np.array(sorted(pinned));dist=dijkstra(G,directed=False,indices=pins,min_only=True)
def smoother(t):
 t=np.clip(t,0,1);return t**3*(10-15*t+6*t*t)
collar=smoother(dist/12)
# target is coherent analytic chart; use a bounded C∞ chart correction, not an extra smoothing solve.
proposal=9*np.tanh((C['targetZmm']-z)/9)*collar
proposal[pins]=0
active=np.abs(proposal)>1e-10;highActive=S[:,active].getnnz(1)>0
print('preclearance active low',active.sum(),'max',max(abs(proposal)),'active >3mm',sum(abs(proposal)>3),'high >3mm',sum(abs(S@proposal)>3),'pins',len(pins),flush=True)
# Directional exact triangle-ray clearance in physical posed coordinates.
# For actual Z-only head motion, bind mm displacement transforms by constant 1.12.
tris=np.concatenate([t for _,t in parts])*1000
lo=tris[:,:,:2].min(1);hi=tris[:,:,:2].max(1);grid=defaultdict(list);cell=6.
for ti,(a,b) in enumerate(zip(lo,hi)):
 ia=np.floor(a/cell).astype(int);ib=np.floor(b/cell).astype(int)
 for ix in range(ia[0],ib[0]+1):
  for iy in range(ia[1],ib[1]+1):grid[ix,iy].append(ti)
posLim=np.full(len(P),1000.);negLim=posLim.copy();worldmm=world*1000
for vi in np.flatnonzero(highActive):
 p=worldmm[vi];k=tuple(np.floor(p[:2]/cell).astype(int));ids=np.asarray(grid[k],int)
 if len(ids)==0:continue
 tt=tris[ids];a=tt[:,0,:2];u=tt[:,1,:2]-a;v=tt[:,2,:2]-a;w=p[:2]-a
 det=u[:,0]*v[:,1]-u[:,1]*v[:,0];ok=np.abs(det)>1e-7
 s=np.divide(w[:,0]*v[:,1]-w[:,1]*v[:,0],det,out=np.zeros(len(det)),where=ok)
 t=np.divide(u[:,0]*w[:,1]-u[:,1]*w[:,0],det,out=np.zeros(len(det)),where=ok)
 ok&=(s>=-1e-7)&(t>=-1e-7)&(s+t<=1+1e-7)
 if not ok.any():continue
 zz=tt[:,0,2]+s*(tt[:,1,2]-tt[:,0,2])+t*(tt[:,2,2]-tt[:,0,2]);d=(zz[ok]-p[2])/1.12
 pos=d[d>=0];neg=-d[d<=0]
 if len(pos):posLim[vi]=max(0.,float(pos.min())-.45)
 if len(neg):negLim[vi]=max(0.,float(neg.min())-.45)
# All actual high displacement weights are nonnegative. Each same-sign low displacement is
# capped by the minimum directional clearance divided by the sum of its same-sign support
# at each affected high vertex; the resulting weighted sum never exceeds that clearance.
final=proposal.copy()
for positive,limit in [(True,posLim),(False,negLim)]:
 ids=np.flatnonzero((proposal>0)if positive else(proposal<0));total=np.asarray(S[:,ids].sum(1)).ravel()
 # no postcandidate manual edit; one deterministic geometric clearance gate
 frac=np.divide(limit,total,out=np.full(len(P),1000.),where=total>1e-12)
 for i in ids:
  support=S[:,i].nonzero()[0]
  cap=frac[support].min(initial=1000.)
  # Smooth cap to avoid a discontinuous threshold; only small cap motion is exact zero.
  d=abs(proposal[i]);final[i]=np.sign(proposal[i])*min(d,cap)
DZ=S@final
assert np.all(DZ<=posLim+1e-9) and np.all(DZ>=-negLim-1e-9)
print('clearance result active low',sum(abs(final)>1e-8),'max',max(abs(final)),'active >3mm',sum(abs(final)>3),'high >3mm',sum(abs(DZ)>3),'actual max',abs(DZ).max(),flush=True)
np.savez('study/carrier-protected-input.npz',proposalMM=proposal,actualMM=final,collar=collar,pins=pins,contactSourceHigh=np.flatnonzero(nearTri),exactInnerHigh=innerHigh,posLimitMM=posLim,negLimitMM=negLim)
Path('study/carrier-protect.json').write_text(json.dumps(dict(eligibleLow=int(eligible.sum()),pinnedLow=int(len(pins)),baselineContacts=contact,minClearanceMM=.45,potentialHigh=int(highPotential.sum()),activeLow=int(sum(abs(final)>1e-8)),activeLowOver3MM=int(sum(abs(final)>3)),actualHighOver3MM=int(sum(abs(DZ)>3)),maxHighMM=float(abs(DZ).max()),fixedExactHighInnerSemanticRings=True,fixedInnerOpticAndCrownAttachments=True,outerPreexistingCrossingsMayDisappear=True,crownContactMinYMetres=1.565,rebindingPigments=sorted(pigment)),indent=2))
