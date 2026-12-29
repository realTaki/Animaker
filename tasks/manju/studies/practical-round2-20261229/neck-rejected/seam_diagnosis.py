"""Read-only exact native bridge failure diagnosis; no new model or fit."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from collections import defaultdict
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
from PIL import Image,ImageDraw,ImageFont
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();A=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));C=PosedGLB(D/'candidate-neck-bridge.glb');r=json.load(open(D/'candidate-freeze.json'));q=json.load(open(D/'qa.json'));assert r['candidateSHA256']==q['candidateSHA256'];ap={p.name:p for p in A.parts()};cp={p.name:p for p in C.parts()};n=cp['neck.local-bridge.old-carrier/0'];nb,nm,nh=r['ringCounts'];br=n.points[:nb];hr=n.points[nb+nm:];mid=n.points[nb:nb+nm];bu=np.array(r['normalizedBodyArc']);hu=np.array(r['normalizedHeadArc']);mu=np.array(r['normalizedMiddleArc']);
def interp(p,u):
 p=np.r_[p,p[:1]];u=np.r_[u,1];return np.stack([np.interp(mu,u,p[:,j])for j in range(3)],1)
lo=interp(br,bu);up=interp(hr,hu);v=up-lo;dxz=np.linalg.norm(v[:,[0,2]],axis=1);dy=v[:,1];angle=np.degrees(np.arccos(np.clip((lo[:,[0,2]]-br[:,[0,2]].mean(0))[:,0]*0+1,-1,1))) # replaced by measured atan2 phase mismatch
th0=np.arctan2(lo[:,0]-br[:,0].mean(),lo[:,2]-br[:,2].mean());th1=np.arctan2(up[:,0]-hr[:,0].mean(),up[:,2]-hr[:,2].mean());ad=abs(np.degrees(np.angle(np.exp(1j*(th1-th0)))))
def area(p):return .5*abs(np.sum(p[:,0]*np.roll(p[:,2],-1)-np.roll(p[:,0],-1)*p[:,2]))
# Actual old retained↔removed native head face normal before cut for exactly same original79 directed boundary edges.
head=ap['head/0'];P,ii=np.unique(head.points,axis=0,return_inverse=True);F=ii.reshape(-1)[head.triangles];rawIDs=np.array(r['headCycleRawIDs']);ids=ii.reshape(-1)[rawIDs];E=defaultdict(list)
for j,t in enumerate(F):
 for u,w in zip(t,np.roll(t,-1)):E[tuple(sorted((int(u),int(w))))].append(j)
t=P[F];NN=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);NN/=np.linalg.norm(NN,axis=1,keepdims=True);original=[]
for u,w in zip(ids,np.roll(ids,-1)):
 es=E[tuple(sorted((int(u),int(w))))];assert len(es)==2;original.append(float(np.degrees(np.arccos(np.clip(NN[es[0]]@NN[es[1]],-1,1)))))
# Actual bridge triangle outward radial orientation around local straight source neck axis; not global solid proof for a concave polygon.
z=np.load(D/'topology-preflight-private.npz');axis=z['axis'];orig=z['origin'];t=n.points[n.triangles];cent=t.mean(1);ng=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);ng/=np.linalg.norm(ng,axis=1,keepdims=True);dv=cent-orig;rad=dv-(dv@axis)[:,None]*axis;rad/=np.maximum(np.linalg.norm(rad,axis=1,keepdims=True),1e-30);rd=(rad*ng).sum(1)
ss=q['actualStates'][0]['actualSeamGeometry'];rec={'candidateSHA256':r['candidateSHA256'],'oldPriorSHA256':r['sourceOldSHA256'],'actualHeadRingXZAreaM2':area(hr),'actualBodyRingXZAreaM2':area(br),'actualProjectedRingAreaRatio':area(hr)/area(br),'actual29CorrespondingArcStationYGapMmMinMedianMax':(np.percentile(dy,[0,50,100])*1000).tolist(),'actual29CorrespondingArcHorizontalGapMmMinMedianMax':(np.percentile(dxz,[0,50,100])*1000).tolist(),'actual29CorrespondingArcAngularOffsetDegMinMedianMax':np.percentile(ad,[0,50,100]).tolist(),'actual29HorizontalGapOverVerticalRatioP50P95Max':np.percentile(dxz/dy,[50,95,100]).tolist(),'originalHeadExactSame79EdgeGeometricDihedralP50P95Max':np.percentile(original,[50,95,100]).tolist(),'newHeadExactSame79EdgeGeometricDihedralP50P95Max':[ss['head'][k]for k in('p50Deg','p95Deg','maxDeg')],'newBodyActual10SeamP50P95Max':[ss['body'][k]for k in('p50Deg','p95Deg','maxDeg')],'actualNewBridgeFaceRadialDirectionNegativeCount':int((rd<0).sum()),'actualNewBridgeFaceCount':len(rd),'actualRadialDotP05P50P95':np.percentile(rd,[5,50,95]).tolist(),'scope':'Read-only exact native geometry. Native projected area ratio and actual correspondence slope; geometric same-edge turns directly from physical P/I, not stored N or source normals. Radial dot indicative around measured neck axis, concavity can give negative; no global outwardness proof. No postheld fit.'}
(D/'seam-diagnosis.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
