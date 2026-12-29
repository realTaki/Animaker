"""Read-only old actual Manju neck cut qualification; no model edit or source fit.
Derive local swept plane+radial guard from exact native overlap and old neck cross-sections.
"""
import sys,json,time,hashlib
from pathlib import Path
from collections import defaultdict,deque
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
from strict_crossing_gate import cross_exact
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();T=time.monotonic();SRC=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));assert sha(SRC)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476';m=PosedGLB(SRC);parts={p.name:p for p in m.parts()};roster={n:(a,j,pr)for a,j,n,pr in m.surfaces()};head=parts['head/0'];body=parts['skin.shared-body-field/0'];hp=head.points;hf=head.triangles;bp=body.points;bf=body.triangles
rawHead=m.array(roster['head/0'][2]['attributes']['POSITION']);rawBody=m.array(roster['skin.shared-body-field/0'][2]['attributes']['POSITION']);p,idx,ii=np.unique(rawHead,axis=0,return_index=True,return_inverse=True);ii=ii.reshape(-1);f=ii[hf];assert np.max(abs(hp-rawHead))<1e-7 and np.max(abs(bp-rawBody))<1e-7;P=p;F=f
pairs=cross_exact(p,f,rawBody,bf);assert len(pairs)==231;contactF=np.unique(pairs[:,0]);contactV=np.unique(f[contactF]);
# True old lower neck sections from actual P/I at three levels below any chin geometry, no arbitrary axis fit.
sections=[]
for y in (1.323,1.328,1.333):
 q=p[f];seg=[]
 for a,b in ((0,1),(1,2),(2,0)):
  v=q[:,a];w=q[:,b];ok=(v[:,1]-y)*(w[:,1]-y)<0;seg.append(v[ok]+((y-v[ok,1])/(w[ok,1]-v[ok,1]))[:,None]*(w[ok]-v[ok]))
 Q=np.concatenate(seg);c=(Q.min(0)+Q.max(0))/2;sections.append((y,c,Q))
Y=np.array([i[0]for i in sections]);C=np.array([i[1]for i in sections]);coef=np.linalg.lstsq(np.c_[Y-1.328,np.ones(len(Y))],C[:,[0,2]],rcond=None)[0];axis=np.array([coef[0,0],1.,coef[0,1]]);axis/=np.linalg.norm(axis);origin=np.array([coef[1,0],1.328,coef[1,1]]);d=p-origin;ax=d@axis;rad=np.linalg.norm(d-ax[:,None]*axis,axis=1)
# Prospective local axial plane placed above all actual contact face vertices +1.5mm; radial guard encloses actual measured neck+contact support plus margins. Cut only connected lower-neck domain.
cut=float(ax[contactV].max()+.0015);radNative=max(float(np.linalg.norm((Q-origin)-((Q-origin)@axis)[:,None]*axis,axis=1).max())for _,_,Q in sections);rguard=max(float(rad[contactV].max()+.0015),radNative+.005);g=np.maximum(ax-cut,rad-rguard);neg=g<0
E=defaultdict(list)
for j,t in enumerate(f):
 for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(j)
edge=np.array(list(E));kee=neg[edge].all(1);ed=edge[kee];G=coo_matrix((np.ones(len(ed)*2),(np.r_[ed[:,0],ed[:,1]],np.r_[ed[:,1],ed[:,0]])),shape=(len(p),len(p))).tocsr();_,labels=connected_components(G,directed=False);seed=int(np.argmin(p[:,1]));sel=neg&(labels==labels[seed]);assert neg[seed]and sel[contactV].all();# Protect any other disconnected below field component (e.g. low anterior jaw).
G0=g.copy();g[neg&~sel]=np.abs(g[neg&~sel]);assert np.all(g[contactV]<0)
inside=(g[f]<0);drop=np.flatnonzero(inside.all(1));split=np.flatnonzero(inside.any(1)&~inside.all(1));assert set(contactF)<=set(drop),('all 231 overlapped head triangles not inside local cut');assert len(drop)>0 and len(split)>0
# Actual interpolated physical edge cut points, preserve actual triangle winding.
newPts=[];splitId={};segments=[];parents={}
for j in split:
 t=f[j];pts=[]
 for a,b in zip(t,np.roll(t,-1)):
  if (g[a]<0)!=(g[b]<0):
   key=tuple(sorted((int(a),int(b))))
   if key not in splitId:
    u,v=key;z=g[u]/(g[u]-g[v]);q=p[u]+z*(p[v]-p[u]);splitId[key]=len(newPts);newPts.append(q);parents[len(newPts)-1]=[int(u),int(v),float(z)]
   pts.append(splitId[key])
 assert len(pts)==2;segments.append(pts)
Q=np.asarray(newPts);ng=defaultdict(list)
for a,b in segments:ng[a].append(b);ng[b].append(a)
assert len(ng)==len(Q)and all(len(v)==2 for v in ng.values());order=[0];pr=-1
while True:
 k=order[-1];nx=next(a for a in ng[k]if a!=pr)
 if nx==order[0]:break
 assert nx not in order;order.append(nx);pr=k
assert len(order)==len(Q),('multi cut-loop',len(order),len(Q))
# Angular parameter about measured neck centerline/actual body ring (record angle monotonicity, not force reorder).
q0=Q[order];center=origin+axis*cut;theta=np.arctan2(q0[:,0]-center[0],q0[:,2]-center[2]);diff=np.angle(np.exp(1j*(np.roll(theta,-1)-theta)));# sign chosen by cycle, unwrap total ±2pi
negative=int((diff< -1e-6).sum());positive=int((diff>1e-6).sum());
# Exact native body cap cut: original V5 method, same actual skin ring.
cap=np.flatnonzero((rawBody[bf][:,:,1]>1.3399).all(1));assert len(cap)==8;bf1=np.delete(bf,cap,axis=0);e=defaultdict(list)
for t in bf1:
 for u,v in zip(t,np.roll(t,-1)):e[tuple(sorted((int(u),int(v))))].append((int(u),int(v)))
nexts={v[0][0]:v[0][1]for v in e.values()if len(v)==1};assert len(nexts)==10;bo=[min(nexts)]
while nexts[bo[-1]]!=bo[0]:bo.append(nexts[bo[-1]])
assert len(bo)==10;br=rawBody[bo];cc=br.mean(0);aa=np.arctan2(br[:,0]-cc[0],br[:,2]-cc[2]);dd=np.angle(np.exp(1j*(np.roll(aa,-1)-aa)));# Ordered body boundary has real non-monotone polar events; retain exact directed cycle and use normalized arc, not polar sorting.
# Determine actual protected skin boundary, original eye/mouth apertures and all high anterior jaw vertices untouched by cut fields.
oldbound={i for k,v in E.items()if len(v)==1 for i in k};assert not(set(contactV)&oldbound)and not any(sel[list(oldbound)]);chin=np.flatnonzero((p[:,2]>.060)&(p[:,1]<1.38));assert not sel[chin].any(),('anterior jaw cut',int(sel[chin].sum()))
rec={'originalNativeSHA256':sha(SRC),'actualHeadPhysicalV':len(p),'actualHeadRawV':len(rawHead),'actualHeadT':len(f),'actualOriginalHeadBodyStrictPairs':len(pairs),'actualHeadContactTriangles':len(contactF),'actualAllContactTrianglesInsideLocalDrop':True,'actualOldLowerNeckSections':[{'yM':y,'centerM':c.tolist(),'nativeSectionPointCount':len(q),'actualBoundsM':[q.min(0).tolist(),q.max(0).tolist()]}for y,c,q in sections],'actualSweptNeckAxisOriginM':origin.tolist(),'actualSweptNeckAxisDirection':axis.tolist(),'axialCutStationM':cut,'axialGuardMarginMm':1.5,'radialGuardM':rguard,'radialNativeLowerNeckMaxM':radNative,'actualCutLoopPointCount':len(q0),'actualCutLoopBoundsM':[q0.min(0).tolist(),q0.max(0).tolist()],'actualCutLoopYRangeRelativeBodyMm':(np.array([q0[:,1].min(),q0[:,1].max()])-1.34).tolist(),'cutLoopAnglesPositiveNegative':[positive,negative],'cutLoopPolarAngleSumDeg':float(np.degrees(diff.sum())),'cutLoopLengthM':float(np.linalg.norm(np.roll(q0,-1,axis=0)-q0,axis=1).sum()),'cutLoopEdgeLengthMmMinMedianMax':(1000*np.percentile(np.linalg.norm(np.roll(q0,-1,axis=0)-q0,axis=1),[0,50,100])).tolist(),'actualDroppedHeadFaceCount':len(drop),'actualSplitHeadFaceCount':len(split),'actualPreservedHeadFaceCount':len(f)-len(drop)-len(split),'actualExistingFaceBoundaryVerticesProtected':len(oldbound),'actualProtectedAnteriorChinVertices':len(chin),'actualDisconnectedNegativeVertsRetained':int((neg&~sel).sum()),'actualBodyCapFaceIndices':cap.tolist(),'actualBodyRingVertexIDsOrdered':bo,'actualBodyRingBoundsM':[br.min(0).tolist(),br.max(0).tolist()],'actualBodyRingPolarAnglesDiffDeg':np.degrees(dd).tolist(),'actualSourceScope':'Local swept-neck axial+radial signed field from exact existing old native mesh and contact; protect separate below axial chin component. No geometry candidate or fit. Scalar interpolated along actual triangle edges.'}
np.savez_compressed(D/'cut-private.npz',p=p,f=f,ii=ii,idx=idx,g=g,drop=drop,split=split,cutPoints=Q,cutOrder=np.array(order),cutParents=np.array([parents[i]for i in range(len(Q))]),bodyCap=cap,bodyRing=np.array(bo),axis=axis,origin=origin,cutStation=cut,radial=rguard);rec['privatePreflightSHA256']=sha(D/'cut-private.npz');rec['elapsedSeconds']=time.monotonic()-T;(D/'preflight.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
