"""Actual frozen user-owned native Willow boot source only. No synthetic source."""
from pathlib import Path
import sys,json,hashlib,numpy as np
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
P0=Path('${ANIMAKE_PRIOR_PERIODIC_STUDY}/candidate-native.glb')
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
EXPECT='cd1b03348927b28fbdb6df03aed0ea5274cd9c11c0d1e9fa23cdb1a76ffb02c0'
NODE=267;PART='Suede boot l/0';CUT=.065
def source():
 assert S(P0)==EXPECT
 g=PosedGLB(P0);p=g.parts(only=[PART])[0];n,_,name,pr=next(x for x in g.surfaces()if x[2]==PART);assert n==NODE and len(p.triangles)==10192
 raw={k:g.array(i)for k,i in pr['attributes'].items()};assert set(raw)=={'POSITION','NORMAL','JOINTS_0','WEIGHTS_0'} and not pr.get('targets')
 F=p.triangles;P=p.points;sel=np.flatnonzero(P[F].mean(1)[:,2]>=CUT);assert len(sel)==578
 return g,p,pr,raw,sel
def rim(p,sel,raw,g):
 P,F=p.points,p.triangles;Q,inv=np.unique(np.round(P,7),axis=0,return_inverse=True);f=inv[F[sel]];outside=np.setdiff1d(np.arange(len(F)),sel)
 rawDirected=F[sel][:,[[0,1],[1,2],[2,0]]].reshape(-1,2);e=inv[rawDirected];es=np.sort(e,axis=1);ev,counts=np.unique(es,axis=0,return_counts=True);edgeCount={tuple(v):k for v,k in zip(ev,counts)};bd=[(tuple(a),tuple(b))for a,b in zip(e,rawDirected)if edgeCount[tuple(sorted(a))]==1]
 assert len(bd)==78 and all(counts<=2)
 nxt={a[0]:a[1]for a,b in bd};prev={a[1]:a[0]for a,b in bd};assert len(nxt)==len(prev)==len(bd) and set(nxt)==set(prev)
 start=min(nxt);loop=[start]
 while nxt[loop[-1]]!=start:
  assert nxt[loop[-1]]not in loop;loop.append(nxt[loop[-1]])
 assert len(loop)==78
 # Same exact native raw rim representatives from retained outside, never move these.
 useout=set(F[outside].ravel());usein=set(F[sel].ravel());rimRaw=[];groups=[]
 for i in loop:
  ids=np.flatnonzero(inv==i);inside=[int(j)for j in ids if j in usein];outsideIDS=[int(j)for j in ids if j in useout]
  assert inside and outsideIDS
  j=outsideIDS[0];rimRaw.append(j);groups.append({'sourceWeld':int(i),'selectedOriginalRawIDs':inside,'outsideOriginalRawIDs':outsideIDS,'referenceRawID':int(j),'copiesMaxWorldGapM':float(np.max(np.linalg.norm(P[ids]-P[j],axis=1)))})
 rimRaw=np.array(rimRaw);r=P[rimRaw];center=(r[:,:2].min(0)+r[:,:2].max(0))/2
 theta=np.arctan2(r[:,1]-center[1],r[:,0]-center[0]);dtheta=np.angle(np.exp(1j*(np.roll(theta,-1)-theta)));direction=int(np.sign(dtheta.sum()))
 # Check actual direct preserved weights at all coincident copies, independently at actual held candidate poses later.
 Ji,Wi=raw['JOINTS_0'],raw['WEIGHTS_0'];skin=g.doc['skins'][g.nodes[NODE]['skin']]
 def wvec(j):
  result=np.zeros(len(skin['joints']));np.add.at(result,Ji[j],Wi[j]);return result
 maxw=0.;maxraw=0.
 for v in groups:
  j=v['referenceRawID'];ids=np.array(v['selectedOriginalRawIDs']+v['outsideOriginalRawIDs']);maxw=max(maxw,max(np.linalg.norm(wvec(i)-wvec(j),1)for i in ids));maxraw=max(maxraw,float(np.max(np.linalg.norm(raw['POSITION'][ids]-raw['POSITION'][j],axis=1))))
 # Exact raw duplicate equality in position and skin value (skin index order may differ, compare by owner).
 return {'rawIDs':rimRaw,'point':r,'centerXY':center,'theta':theta,'directedSign':direction,'thetaStep':dtheta,'outside':outside,'inv':inv,'groups':groups,'actualMaxRimCoincidentWeightL1':maxw,'actualMaxRawRimCopyPositionGapM':maxraw,'actualRimCopiesWorldGapMaxM':max(v['copiesMaxWorldGapM']for v in groups)}
