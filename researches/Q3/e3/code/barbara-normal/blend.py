"""Original geometry-only compatible cap overlap normal blending, no source authored N."""
from pathlib import Path
import json,hashlib,time,numpy as np
from preflight import geom,smooth,nearest,unit,S
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(P,F,I):
 h=hashlib.sha256()
 for x in [P,F,I]:h.update(np.ascontiguousarray(x).tobytes())
 return h.hexdigest()
def ease(t):
 t=np.clip(t,0,1);return t*t*(3-2*t)
def blend(P,F,I,A):
 ts=P[F];child=np.flatnonzero(I==0);host=np.flatnonzero(I==1);p=ts[child].reshape(-1,3);keys,first,inv=np.unique(np.round(p,7),axis=0,return_index=True,return_inverse=True);p=p[first];a=A[child].reshape(-1,3)[first];ct=inv.reshape(-1,3)
 tn=unit(np.cross(ts[child,1]-ts[child,0],ts[child,2]-ts[child,0]));inc=[[]for _ in p];adj=[set()for _ in p]
 for f,t in enumerate(ct):
  for i,j in zip(t,np.roll(t,-1)):
   inc[i].append(f);adj[i].add(int(j));adj[j].add(int(i))
 protected=np.array([np.min(tn[z]@tn[z].T)<np.cos(np.deg2rad(60))for z in inc],bool)
 rr=[nearest(q,ts[host],A[host])for q in p];dd=np.array([v[0]for v in rr]);H=np.array([v[2]for v in rr]);dot=np.sum(H*a,axis=1);cut=np.cos(np.deg2rad(45))
 active=(dd<=.008)&(dot>=cut)&~protected&(np.linalg.norm(a,axis=1)>.99)&(np.linalg.norm(H,axis=1)>.99)
 w=np.zeros(len(p));w[active]=.85*ease(1-dd[active]/.008)*ease((dot[active]-cut)/(1-cut))
 delta=w[:,None]*(H-a);smooth_delta=np.zeros_like(delta)
 for i in np.flatnonzero(active):
  ni=sorted(adj[i]);smooth_delta[i]=.7*delta[i]+.3*np.mean(delta[ni],axis=0)if ni else delta[i]
 out=a.copy();out[active]=unit(a[active]+smooth_delta[active]);B=A.copy()
 # No normalization/reconstruction at inactive corners to preserve exact arrays.
 flat=B[child].reshape(-1,3);use=active[inv];flat[use]=out[inv[use]];B[child]=flat.reshape(-1,3,3)
 changed=np.any(B!=A,axis=2);allowed=np.zeros_like(changed);allowed[child]=use.reshape(-1,3);assert not np.any(changed&~allowed)
 protected_mask=np.zeros_like(changed);protected_mask[child]=protected[inv].reshape(-1,3);assert not np.any(changed&protected_mask)
 mask=changed[child].ravel()
 ang=lambda x,y:np.degrees(np.arccos(np.clip(np.sum(x*y,axis=-1),-1,1)))
 info={'actualChild0Vertices':len(p),'near8mm':int((dd<=.008).sum()),'nearCompatible45':int(((dd<=.008)&(dot>=cut)).sum()),'protectedSharpWithinNearCompatible':int(((dd<=.008)&(dot>=cut)&protected).sum()),'activeVertices':int(active.sum()),'changedCorners':int(changed.sum()),'changedTriangles':int(np.any(changed,1).sum()),'protectedCornersUnchanged':bool(not np.any(changed&protected_mask)),'nonactiveCornersExact':bool(np.array_equal(A[~allowed],B[~allowed])),'activeHostNormalMeanDegreesBefore':float(np.mean(ang(a[active],H[active])))if active.any()else None,'activeHostNormalMeanDegreesAfter':float(np.mean(ang(out[active],H[active])))if active.any()else None,'maxActualNormalChangeDegrees':float(np.max(ang(A[changed],B[changed])))if changed.any()else 0}
 return B,changed,allowed,protected_mask,info
if __name__=='__main__':
 assert not list((D/'candidate').iterdir()) and not list((D/'evaluation').iterdir())
 P,F,I=geom();A=smooth(P,F,I);t=time.perf_counter();B,changed,allowed,protected,info=blend(P,F,I,A)
 norm=lambda x:np.linalg.norm(x,axis=-1)
 # Context includes possible unused degenerate source triangles; modified and target hair normal field must be unit and finite.
 info.update({'AHairFiniteUnit':bool(np.isfinite(A[I<4]).all() and np.max(np.abs(norm(A[I<4])-1))<1e-9),'BHairFiniteUnit':bool(np.isfinite(B[I<4]).all() and np.max(np.abs(norm(B[I<4])-1))<1e-9),'geometryDigest':digest(P,F,I),'actualSourceGeometrySHA256':sha(S/'private-geometry-arrays.json'),'actualSourceComponentReceiptSHA256':sha(S/'private-component-receipt.json'),'geometryVertices':len(P),'geometryTriangles':len(F),'runtimeSeconds':time.perf_counter()-t})
 np.savez_compressed(D/'candidate/normal-fields.npz',A=A,B=B,changed=changed,allowed=allowed,protected=protected)
 (D/'candidate/fit-receipt.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))
