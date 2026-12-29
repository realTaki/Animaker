"""Observed genuine native surface sample track qualification; no pose/fit."""
from pathlib import Path
import numpy as np,json,hashlib,sys
from scipy.spatial import cKDTree
D=Path(__file__).parent;O=Path('${ANIMAKE_SIROINO_SOURCE_AUDIT_ROOT}');sys.path.insert(0,str(O));from reduce import repair
s=np.load(O/'PC-source-private.npz');m=np.load(O/'Mobile-source-private.npz');u=np.load(D/'qualification-private.npz')
P,F=s['P'],s['F'];M,I=m['P'],m['F'];W,_=repair(s);V,_=repair(m);jid=u['jointIDs'];ids=u['ids'][u['ok']]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
# Reuse exact closest point implementation only, no repeated prior qualification.
code=(D/'qualify.py').read_text();exec(code[code.index('def normals'):code.index('pn,fn=')]);exec(code[code.index('def closest'):code.index('ids=np.flatnonzero')])
pn,fn=normals(P,F);mn,mfn=normals(M,I);fi=u['sourceRegionFaceIDs'];T=P[F[fi]];cent=T.mean(1);tree=cKDTree(cent);ra=np.linalg.norm(T-cent[:,None,:],axis=-1).max()
active=np.zeros(len(M),bool);active[ids]=True;a=np.flatnonzero(u['reg'] & active[I].any(1));bs=np.array([[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
rows=[];priv=[]
for f0 in a:
 for j,bar0 in enumerate(bs):
  x=bar0@M[I[f0]];ix=tree.query(x,k=min(len(T),32))[1];d,b=closest(x,T[ix]);r0=np.sqrt(d.min())+ra+1e-12;ix=np.asarray(tree.query_ball_point(x,r0));d,b=closest(x,T[ix]);k=int(np.argmin(d));sf=fi[ix[k]];bar=b[k];q=bar@P[F[sf]];dist=np.linalg.norm(x-q);n=mfn[f0]@fn[sf];wv=bar@W[F[sf]];common=wv[jid].sum();ok=dist<=.008 and n>=.60 and common>=.98
  rows.append({'targetFace':int(f0),'targetFixedQuadratureIndex':j,'sourceFace':int(sf),'sourceClosestDistanceMm':float(dist*1000),'trueGeomNormalDot':float(n),'sourceSemanticWeightMass':float(common),'qualified':bool(ok)})
  priv.append((f0,bar0,sf,bar,q,wv))
ok=np.array([x['qualified']for x in rows]);d=np.array([x['sourceClosestDistanceMm']for x in rows]);n=np.array([x['trueGeomNormalDot']for x in rows]);good=np.flatnonzero(ok);target_faces=np.asarray([x[0]for x in priv]);support=np.bincount(I[target_faces[ok]].ravel(),minlength=len(M))[ids]
r={'scope':'Actual source rest facet and known target triangle quadrature; no new geometry or posed scoring, all correspondence from true source-assisted native rest mesh. Source outside fixed semantic region never queried. Fixed four barycentric samples per actual target triangle with at least one eligible inner vertex.','sourceQualificationSHA256':sha(D/'qualification.json'),'mobileRegionFaces':int(u['reg'].sum()),'actualAffectedTargetFaces':len(a),'actualDenseSurfaceSamples':len(rows),'actualQualifiedSamples':int(ok.sum()),'actualQualifiedFraction':float(ok.mean()),'actualRestClosestP50P95MaxMm':np.percentile(d,[50,95,100]).tolist(),'actualNormalDotMinMedian':[float(n.min()),float(np.median(n))],'actualMinQualifiedInteriorIncidentSamples':int(support.min()),'qualified':bool(ok.mean()>=.95 and support.min()>=4),'rows':rows}
(D/'qualification-dense.json').write_text(json.dumps(r,indent=2)+'\n')
np.savez_compressed(D/'qualification-dense-private.npz',targetFace=target_faces,alpha=np.array([x[1]for x in priv]),sourceFace=np.array([x[2]for x in priv]),bary=np.array([x[3]for x in priv]),sourcePoint=np.array([x[4]for x in priv]),sourceWeight=np.array([x[5]for x in priv]),ok=ok)
print({k:v for k,v in r.items()if k!='rows'})
