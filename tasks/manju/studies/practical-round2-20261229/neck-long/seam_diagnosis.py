"""Read-only actual frozen connector facet diagnosis: no new stations or candidate."""
from pathlib import Path
from collections import defaultdict
import sys,json,hashlib,time
import numpy as np
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
T=time.monotonic();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();A=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));C=PosedGLB(D/'candidate-neck-bridge.glb');G=json.loads((D/'candidate-freeze.json').read_text());z=np.load(D/'topology-preflight-private.npz');assert sha(D/'candidate-neck-bridge.glb')==G['candidateSHA256']
a={p.name:p for p in A.parts()};c={p.name:p for p in C.parts()};O=z['polarOriginXZ'];H='head/0';B='skin.shared-body-field/0';N='neck.local-bridge.old-carrier/0';p=c[N].points;f=c[N].triangles;nb,nm,nu=G['ringCounts'];rings=[p[:nb],p[nb:nb+nm],p[nb+nm:]]
def unit(p):return p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-30)
def normals(P,F):
 q=P[F];return unit(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]))
def E(F):
 e=defaultdict(list)
 for i,t in enumerate(F):
  for u,v in zip(t,np.roll(t,-1)):e[tuple(sorted((int(u),int(v))))].append(i)
 return e
def phase(P):
 q=P[:,[0,2]]-O;return np.mod(np.arctan2(q[:,0],q[:,1])+np.pi,2*np.pi)/(2*np.pi)
def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def query(P,s):
 u=phase(P);assert np.all(np.diff(u)>0);ss=np.where(s<u[0],s+1,s);U=np.r_[u,u[0]+1];ii=np.clip(np.searchsorted(U,ss,side='right')-1,0,len(u)-1);kk=(ii+1)%len(u);a=P[ii][:,[0,2]]-O;b=P[kk][:,[0,2]]-O;th=2*np.pi*s-np.pi;d=np.stack([np.sin(th),np.cos(th)],1);lam=-cross2(a,d)/cross2(b-a,d);q=P[ii]+lam[:,None]*(P[kk]-P[ii]);return q,((q[:,[0,2]]-O)*d).sum(1)
def stat(x):return np.percentile(np.array(x),[0,50,95,100]).tolist()
def corr(x,y):
 x=np.array(x);y=np.array(y);return None if min(x.std(),y.std())<1e-12 else float(np.corrcoef(x,y)[0,1])
def ang(a,b):return float(np.degrees(np.arccos(np.clip(a@b,-1,1))))
Nn=normals(p,f);Ne=E(f);data={}
for label,name,st,n,ids in [('body',B,0,nb,G['bodyCycleRawIDs']),('head',H,nb+nm,nu,G['headCycleRawIDs'])]:
 host=c[name];q=host.points;P,ii=np.unique(q,axis=0,return_inverse=True);ii=ii.reshape(-1);F=ii[host.triangles];e=E(F);N0=normals(P,F);old=a[name];oldF=ii[old.triangles];olde=E(oldF);oldN=normals(P,oldF);rs=ii[np.array(ids)];rows=[]
 for i in range(n):
  j=(i+1)%n;u,v=int(rs[i]),int(rs[j]);key=tuple(sorted((u,v)));k=e[key];kk=Ne[tuple(sorted((st+i,st+j)))];assert len(k)==len(kk)==1;k=k[0];kk=kk[0];tri=f[kk];third=int(next(z for z in tri if z!=st+i and z!=st+j))
  A0,A1=p[st+i],p[st+j];A2=p[third];M=(A0+A1)/2;edge=unit(A1-A0);w=A2-M;perp=w-edge*(edge@w);dy=float(abs(w[1]));plane=float(abs(w@N0[k]));angle=ang(N0[k],Nn[kk]);q2=unit((M[[0,2]]-O));obs=float(w[[0,2]]@q2);host_radial=N0[k][[0,2]]@q2
  # Actual radial gap along center angle across exact lower/upper native polygons; descriptive not causal.
  s=phase(M[None]);lo,r0=query(rings[0],s);up,r1=query(rings[-1],s);gap=float(r1[0]-r0[0]);L=float(up[0,1]-lo[0,1]);oldadj=olde[key];oldAngle=ang(oldN[oldadj[0]],oldN[oldadj[1]]) if len(oldadj)==2 else None
  rows.append({'boundaryEdgeIndex':i,'nativeHostPhysicalEdgeIDs':[u,v],'bridgeTriangleID':kk,'actualThirdBridgeVertexID':third,'worldMidpointM':M.tolist(),'commonPolarDeg':float(np.degrees(s[0]*2*np.pi-np.pi)),'actualEdgeLengthMm':float(np.linalg.norm(A1-A0)*1000),'actualFacetAngleDeg':angle,'actualOldAcrossSameEdgeDeg':oldAngle,'actualThirdVertexAxialGapMm':dy*1000,'actualThirdVertexRadialDisplacementMm':obs*1000,'actualThirdVertexHostTangentPlaneDistanceMm':plane*1000,'actualThirdVertexPerpDistanceMm':float(np.linalg.norm(perp)*1000),'actualUpperMinusLowerRadiusMm':gap*1000,'actualUpperLowerRadiusGapOverAxialLength':abs(gap)/L,'actualHostFaceNormalY':float(N0[k][1]),'actualBridgeFaceNormalY':float(Nn[kk][1]),'actualHostRadialNormalDot':float(host_radial)})
 # Prior cap angle intentionally not a smooth external adjacency; body original real continuation comparison meaningful.
 vals=lambda k:[r[k]for r in rows]
 data[label]={'edgeCount':n,'actualSeamAngleDegMinMedianP95Max':stat(vals('actualFacetAngleDeg')),'actualOldAcrossSameEdgeDegMinMedianP95Max':stat(vals('actualOldAcrossSameEdgeDeg')),'nativeOriginalAcrossEdgeScope':'Old cap underside angle not an external continuous shoulder transition' if label=='head' else 'Actual previous intact native body continuation','actualEdgeLenMmMinMedianP95Max':stat(vals('actualEdgeLengthMm')),'actualThirdAxialMmMinMedianP95Max':stat(vals('actualThirdVertexAxialGapMm')),'actualThirdRadialMmMinMedianP95Max':stat(vals('actualThirdVertexRadialDisplacementMm')),'actualThirdHostTangentPlaneDistanceMmMinMedianP95Max':stat(vals('actualThirdVertexHostTangentPlaneDistanceMm')),'actualRadialGapOverAxialMinMedianP95Max':stat(vals('actualUpperLowerRadiusGapOverAxialLength')),'anglePearsonWithRadiusGapOverAxial':corr(vals('actualFacetAngleDeg'),vals('actualUpperLowerRadiusGapOverAxialLength')),'anglePearsonWithNativeEdgeLength':corr(vals('actualFacetAngleDeg'),vals('actualEdgeLengthMm')),'worstFive':sorted(rows,key=lambda r:-r['actualFacetAngleDeg'])[:5],'actualPerEdgeRows':rows}
allturn=[]
for key,v in Ne.items():
 if len(v)!=2:continue
 angle=ang(Nn[v[0]],Nn[v[1]]);tag='middleRing' if all(nb<=i<nb+nm for i in key) else 'bridgeDiagonalOrMeridian';allturn.append({'edge':list(key),'triangleIDs':v,'kind':tag,'turnDeg':angle})
report={k:{'count':len(x),'angle':stat([q['turnDeg']for q in x]),'above30':sum(q['turnDeg']>30 for q in x),'above65':sum(q['turnDeg']>65 for q in x)}for k in ('middleRing','bridgeDiagonalOrMeridian')if len(x:=[q for q in allturn if q['kind']==k])}
center=[q[:,[0,2]].mean(0).tolist()for q in rings];bounds=[(q[:,[0,2]].max(0)-q[:,[0,2]].min(0)).tolist()for q in rings]
r={'candidateSHA256':sha(D/'candidate-neck-bridge.glb'),'previousFailedBridgeSHA256':json.loads((D/'topology-preflight.json').read_text())['originalFailedBridgeSHA256'],'nativeRimMeanXZCentersM':center,'nativeRimWidthsDepthsM':bounds,'nativeRimCentroidShiftLowerToUpperMm':(1000*(np.array(center[-1])-np.array(center[0]))).tolist(),'nativeActualSharedSeamGeometry':data,'actualInternalBridgeFacetTurns':report,'actualWorstInternalEdges':sorted(allturn,key=lambda q:-q['turnDeg'])[:10],'scope':'Actual same frozen native P/I. Associations not causal. Continuous Hermite endpoint derivatives are only represented by a single interior sampled ring; true triangle secant across longitudinal and angular spacing determines normal. Old body-ring previous continuation is meaningful; original upper cap angle intentionally not smooth. No new candidate, refit or extra sampled geometry.','elapsedSeconds':time.monotonic()-T};(D/'seam-diagnosis.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({**r,'nativeActualSharedSeamGeometry':{k:{n:v for n,v in j.items()if n!='actualPerEdgeRows'}for k,j in data.items()}},indent=2))
