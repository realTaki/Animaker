import numpy as np, scipy.sparse as sp,json,hashlib,importlib.util,sys,time
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra
from scipy.interpolate import CubicSpline
from collections import defaultdict
from pathlib import Path
spec=importlib.util.spec_from_file_location('glb','pilot-glb.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);A=mod.Asset('study/baseline.glb')
from strict_crossing_gate import cross_exact
q=np.load('study/fair-input.npz');P=np.asarray(json.load(open('study/rest-cage.json'))['high']);I=q['I'];S=sp.load_npz('study/cc1-linear.npz');src=json.load(open('tasks/pilot/profile/pilot-neutral-quads.json'));cfg=json.load(open('tasks/pilot/profile/pilot-malar-rest.json'));chart=json.load(open('study/carrier-chart.json'))
x,y,z=P.T*1000;raw=S@np.asarray(src['vertices']);v=raw[I];n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);N=np.zeros_like(raw)
for k in range(3):np.add.at(N,I[:,k],n)
N/=np.linalg.norm(N,axis=1)[:,None]
observ=np.asarray(chart['sagittalSourceSamples']);C=CubicSpline(observ[:,0],observ[:,1],bc_type='natural')
def smoother(t):
 t=np.clip(t,0,1);return t**3*(10-15*t+6*t*t)
w=smoother((y-1480)/90);coef=np.asarray(chart['coefficients']);A2=coef[0,0]*(1-w)+coef[1,0]*w;B4=coef[0,1]*(1-w)+coef[1,1]*w
target=C(y)-A2*(abs(x)/65)**2-B4*(abs(x)/65)**4
world,idx=A.world_mesh('Face');assert np.array_equal(I,idx)
eligible=(abs(x)<70)&(y>1468)&(y<1615)&(z>12)&(N[:,2]>.18)
# High semantic contacts sidestep the excessively broad CC1 low support of inner ring.
loops=json.load(open('study/rest-cage.json'))['loops'];ring=set()
for name,rings in loops.items():
 for r in (rings[2:] if name.startswith('Orbit') else rings):ring.update(r)
ring=np.array(sorted(ring));trueRingTri=np.isin(I,ring).any(1)
hard=np.zeros(len(P),bool);hard[ring]=True;hard[I[trueRingTri].ravel()]=True
# Pin actual mouth shape support and its immediate surface collar; preserve original neck support.
md=np.any(abs(A.arr(221))>1e-9,axis=1)
hard[I[md[I].any(1)].ravel()]=True
hard|=S[:,cfg['neckAttachmentPins']].getnnz(1)>0
pinned=hard|~eligible
headPotential=(~pinned[I]).any(1);triOld=world[I]
worldLo=triOld[headPotential].min((0,1))-.015;worldHi=triOld[headPotential].max((0,1))+.015
pigment={'Neutral_brow_1','Neutral_brow_2','Fine_raised_lid_crease','Fine_raised_lid_crease_1'}
parts=[];contacts={};nearAttach=np.zeros(len(P),bool)
for name in A.nodes:
 if name=='Face' or name in pigment:continue
 p,ii=A.world_mesh(name);t=p[ii];close=((t.max(1)>=worldLo)&(t.min(1)<=worldHi)).all(1)
 if not close.any():continue
 parts.append((name,t[close].copy()))
 old=cross_exact(world,I,p,ii,selected_a=headPotential,selected_b=close);rows=old[:,0]
 contacts[name]=dict(original=int(len(rows)))
 if name=='Hair':rows=rows[(P[I[rows],1].max(1)>=1.565)]
 elif name not in ('Temporal_roots','Torso','Legs','Coat','Pistol','Neutral_nose_ink'):rows=rows[trueRingTri[rows]]
 hard[I[rows].ravel()]=True
 contacts[name]['fixedHeadFaces']=len(set(rows.tolist()))
 # Very close true mount triangles of stationary eyelids and physical nose are pinned; outer
 # ray safety is enforced separately. Hair contact thresholds apply strictly to crown/roots.
 d=cKDTree(p[np.unique(ii[close])]).query(world)[0]
 threshold=.00075 if name not in ('Hair','Temporal_roots','Torso','Legs','Coat','Pistol','Neutral_nose_ink') else (.002 if name in ('Hair','Temporal_roots') else .003)
 near=d<threshold
 if name=='Hair':near&=P[:,1]>=1.565
 nearAttach|=near
 print(name,contacts[name],flush=True)
hard[I[(nearAttach[I]).any(1)&headPotential].ravel()]=True
pinned=hard|~eligible
# true high graph distance and quintic collar are in physical bind mm. Edge graph is closed.
E=np.unique(np.sort(np.concatenate((I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]),axis=0),axis=1),axis=0)
el=np.linalg.norm(P[E[:,0]]-P[E[:,1]],axis=1)*1000
G=sp.coo_matrix((np.tile(el,2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(P),len(P))).tocsr()
dist=dijkstra(G,directed=False,indices=np.flatnonzero(pinned),min_only=True);collar=smoother(dist/9)
proposal=10*np.tanh((target-z)/10)*collar
proposal[pinned]=0
print('broad eligible',eligible.sum(),'hard ring+attach',hard.sum(),'free',(~pinned).sum(),'proposed >2mm',sum(abs(proposal)>2),flush=True)
# Vertex Z ray clearance relative to fixed physical external triangles (pigment will be carried).
tris=np.concatenate([t for _,t in parts])*1000;lo=tris[:,:,:2].min(1);hi=tris[:,:,:2].max(1);grid=defaultdict(list);cell=6.
for ti,(a,b) in enumerate(zip(lo,hi)):
 ia=np.floor(a/cell).astype(int);ib=np.floor(b/cell).astype(int)
 for ix in range(ia[0],ib[0]+1):
  for iy in range(ia[1],ib[1]+1):grid[ix,iy].append(ti)
posLim=np.full(len(P),1000.);negLim=posLim.copy();worldmm=world*1000
for vi in np.flatnonzero(~pinned):
 p=worldmm[vi];k=tuple(np.floor(p[:2]/cell).astype(int));ids=np.asarray(grid[k],int)
 if not len(ids):continue
 tt=tris[ids];a=tt[:,0,:2];u=tt[:,1,:2]-a;v=tt[:,2,:2]-a;w=p[:2]-a
 det=u[:,0]*v[:,1]-u[:,1]*v[:,0];ok=np.abs(det)>1e-7
 s=np.divide(w[:,0]*v[:,1]-w[:,1]*v[:,0],det,out=np.zeros(len(det)),where=ok);t=np.divide(u[:,0]*w[:,1]-u[:,1]*w[:,0],det,out=np.zeros(len(det)),where=ok)
 ok&=(s>=-1e-7)&(t>=-1e-7)&(s+t<=1+1e-7)
 if not ok.any():continue
 zz=tt[:,0,2]+s*(tt[:,1,2]-tt[:,0,2])+t*(tt[:,2,2]-tt[:,0,2]);d=(zz[ok]-p[2])/1.12
 pos=d[d>=0];neg=-d[d<=0]
 if len(pos):posLim[vi]=max(0.,float(pos.min())-.5)
 if len(neg):negLim[vi]=max(0.,float(neg.min())-.5)
boundP=np.minimum(posLim,10*collar);boundN=np.minimum(negLim,10*collar);boundP[pinned]=boundN[pinned]=0
print('directional quota >2',sum(np.minimum(np.maximum(proposal,0),boundP)>2)+sum(np.minimum(np.maximum(-proposal,0),boundN)>2),flush=True)
# Record only design/input quantities. Actual candidate solve not run here.
np.savez('study/high-carrier-input.npz',P=P,I=I,eligible=eligible,hard=hard,pinned=pinned,ring=ring,E=E,edgeLenMM=el,collar=collar,targetZMM=target,proposalMM=proposal,boundP=boundP,boundN=boundN)
Path('study/high-carrier-guard.json').write_text(json.dumps(dict(eligible=int(eligible.sum()),hardExact=int(hard.sum()),free=int((~pinned).sum()),actualHighRingCount=len(ring),sourceContacts=contacts,sourceFitSHA=hashlib.sha256(Path('study/carrier-chart.json').read_bytes()).hexdigest(),minRayClearanceBindMM=.5,collarMM=9,sourceRootMinBindY=1.565,sourceDepthOriginPx=12,pigments=sorted(pigment)),indent=2))
