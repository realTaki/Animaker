"""Read-only source rest qualification: exact native CC0 Siroino PC and Mobile geometry.
No posed evaluation or candidate fit. Physical source-index domain; no cross-role transfer."""
from pathlib import Path
import numpy as np,json,hashlib,sys
from scipy.spatial import cKDTree
D=Path(__file__).parent;O=Path('${ANIMAKE_SIROINO_SOURCE_AUDIT_ROOT}');sys.path.insert(0,str(O));from reduce import repair
s=np.load(O/'PC-source-private.npz');m=np.load(O/'Mobile-source-private.npz')
P=s['P'];F=s['F'];M=m['P'];I=m['F'];W,srep=repair(s);V,mrep=repair(m);J=s['joints'].tolist();assert J==m['joints'].tolist()and np.array_equal(s['bind'],m['bind'])and np.array_equal(s['parent'],m['parent'])
sha=lambda z:hashlib.sha256(Path(z).read_bytes()).hexdigest()
jid=[J.index(q)for q in ['Hips','UpperLeg_L','Spine']];c=s['bind'][jid[1],:3,3]
def normals(P,F):
 a=P[F];cr=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);v=np.zeros_like(P)
 for i in range(3):np.add.at(v,F[:,i],cr)
 norm=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
 return norm(v),norm(cr)
pn,fn=normals(P,F);mn,mfn=normals(M,I)
sel=(M[:,0]>0)&(abs(M[:,1]-c[1])<=.10)&(np.linalg.norm(M[:,[0,2]]-c[[0,2]],axis=1)<.115)&(V[:,jid].sum(1)>.98)
reg=sel[I].all(1);bd=np.zeros(len(M),bool);bd[I[~reg].ravel()]=True;inner=sel&~bd
# Preserve true physical UV seams/attribute discontinuities? W owner must be identical
# across all raw render duplicates, source physical rows are unique by lineage.
assert reg.sum()==144 and inner.sum()==54
# Candidate source face restriction uses existing same side/local semantic hip only;
# source cross-midline thigh is never candidate correspondence.
local=(P[:,0]>=-.002)&(abs(P[:,1]-c[1])<.125)&(np.linalg.norm(P[:,[0,2]]-c[[0,2]],axis=1)<.14)&(W[:,jid].sum(1)>.95)
fi=np.flatnonzero(local[F].all(1));T=P[F[fi]];cent=T.mean(1);tree=cKDTree(cent);ra=np.linalg.norm(T-cent[:,None,:],axis=-1).max()
def closest(x,tri):
 p,q,r=tri.transpose(1,0,2);u=q-p;v=r-p;w=x-p
 uu=np.einsum('ij,ij->i',u,u);vv=np.einsum('ij,ij->i',v,v);uv=np.einsum('ij,ij->i',u,v);wu=np.einsum('ij,ij->i',w,u);wv=np.einsum('ij,ij->i',w,v);d=uu*vv-uv**2
 beta=np.divide(wu*vv-wv*uv,d,out=np.zeros_like(d),where=d>1e-20);gamma=np.divide(wv*uu-wu*uv,d,out=np.zeros_like(d),where=d>1e-20)
 b0=np.c_[1-beta-gamma,beta,gamma];pp=np.einsum('ni,nij->nj',b0,tri);ds=((pp-x)**2).sum(1);ds[(b0<0).any(1)|(d<=1e-20)]=np.inf
 b=b0.copy()
 for i,j in ((0,1),(1,2),(2,0)):
  p=tri[:,i];q=tri[:,j];e=q-p;h=np.clip(np.einsum('ij,ij->i',x-p,e)/np.maximum(np.einsum('ij,ij->i',e,e),1e-20),0,1);d=((p+e*h[:,None]-x)**2).sum(1);z=d<ds;ds[z]=d[z];b[z]=0;b[z,i]=1-h[z];b[z,j]=h[z]
 return ds,b
ids=np.flatnonzero(inner);rows=[];private=[]
for k in ids:
 x=M[k];ix=tree.query(x,k=min(len(T),32))[1];d,b=closest(x,T[ix]);r0=np.sqrt(d.min())+ra+1e-12;ix=np.asarray(tree.query_ball_point(x,r0));d,b=closest(x,T[ix]);j=int(np.argmin(d));f=fi[ix[j]];bar=b[j];q=bar@P[F[f]];dist=np.linalg.norm(x-q);n=mn[k]@fn[f];wv=bar@W[F[f]];common=wv[jid].sum();base=V[k,jid].sum()
 # Actual rest mapping support: <=8mm nearest true surface, normal≥.6, donor and target semantic mass >=98%.
 qualified=dist<=.008 and n>=.60 and common>=.98 and base>=.98
 rows.append({'mobilePhysicalVertex':int(k),'sourceNativeFace':int(f),'trueClosestSurfaceDistanceMm':float(dist*1000),'trueGeomNormalDot':float(n),'sourceSemanticWeightMass':float(common),'targetSemanticWeightMass':float(base),'sourceVsMobileAllWeightsL1':float(np.abs(wv-V[k]).sum()),'qualified':bool(qualified)})
 private.append((f,bar,q,wv))
ok=np.array([r['qualified']for r in rows]);dist=np.array([r['trueClosestSurfaceDistanceMm']for r in rows]);n=np.array([r['trueGeomNormalDot']for r in rows]);wdis=np.array([r['sourceVsMobileAllWeightsL1']for r in rows]);r={'scope':'Actual author low-poly and PC variants share exact60 native bind/parent and target names; not independent anatomy; real native source-assisted 3D rest surface correspondence, not RGB fitting. No pose rendered/scored, no candidate. Exact triangle closest point within fixed local semantic source domain.','sourceFiles':{str(O/x):sha(O/x)for x in ['PC-source-private.npz','Mobile-source-private.npz','PC-original-copy.glb','Mobile-original-copy.glb']},'actualExactBindJointParents':True,'actualPcNativeT':len(F),'actualMobileT':len(I),'sourceOriginalRepairCount':len(srep),'targetOriginalRepairCount':len(mrep),'actualSourceHipFaces':len(fi),'actualTargetHipFaces':int(reg.sum()),'targetInteriorV':len(ids),'actualQualifiedInterior':int(ok.sum()),'actualQualificationFraction':float(ok.mean()),'actualRestClosestDistanceP50P95MaxMm':np.percentile(dist,[50,95,100]).tolist(),'actualRestNormalDotMinMedian':[float(n.min()),float(np.median(n))],'actualRestDonorVsTargetWeightL1MeanMax':[float(wdis.mean()),float(wdis.max())],'actualQualifiedDonorVsTargetWeightL1MeanMax':[float(wdis[ok].mean()),float(wdis[ok].max())]if any(ok)else None,'rows':rows,'qualified':bool(ok.mean()>=.8 and np.sum(ok)>=30)}
(D/'qualification.json').write_text(json.dumps(r,indent=2)+'\n')
np.savez_compressed(D/'qualification-private.npz',reg=reg,inner=inner,ids=ids,ok=ok,face=np.array([x[0]for x in private]),bary=np.array([x[1]for x in private]),sourcePoint=np.array([x[2]for x in private]),sourceWeight=np.array([x[3]for x in private]),jointIDs=jid,center=c,sourceRegionFaceIDs=fi)
print({k:v for k,v in r.items()if k!='rows'})
