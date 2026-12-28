"""Same original nearest-triangle Blender BVH/barycentric transfer map on hybrid C."""
import sys,json,time
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
H=Path(__file__).resolve().parent;R=H.parent;sys.path.insert(0,str(R))
from reduce_blender import bary
from glb_io import sha
def main():
 d=np.load(R/'source'/'source-private.npz');P=d['P'];F=d['I']
 g=np.load(H/'C-geometry-private.npz');V=g['P'];I=g['I'];tr=BVHTree.FromPolygons(P.tolist(),F.astype(int).tolist(),all_triangles=True)
 lut={}
 for j,x in enumerate(P):lut.setdefault(tuple(x.tolist()),j)
 first=np.full(len(P),-1,int)
 for j,f in enumerate(F):
  for k in f:
   if first[k]<0:first[k]=j
 tris=[];weights=[];exactIDs=[];dist=[];t=time.monotonic()
 for x in V:
  ix=lut.get(tuple(x.tolist()))
  if ix is not None:
   ti=first[ix];w=(F[ti]==ix).astype(float);exactIDs.append(ix);dist.append(0.)
  else:
   p,n,ti,dd=tr.find_nearest(Vector(x.tolist()))
   assert ti is not None
   w=bary(np.asarray(p,float),P[F[ti]]);dist.append(float(np.linalg.norm(w@P[F[ti]].astype(float)-x)));exactIDs.append(-1)
  tris.append(int(ti));weights.append(w)
 p=H/'C-map-private.npz';np.savez_compressed(p,P=V,I=I,sourceTriangle=np.asarray(tris),bary=np.asarray(weights),sourceExactVertex=np.asarray(exactIDs))
 q=dict(sameOriginalSourceMapping=True,sourceSHA256=sha(R/'source'/'source-receipt.json'),actualV=len(V),actualT=len(I),exactSourceVertices=int(np.count_nonzero(np.asarray(exactIDs)>=0)),projectionMeanMm=float(np.mean(dist)*1000),projectionMaxMm=float(np.max(dist)*1000),seconds=time.monotonic()-t,privateMapSHA256=sha(p))
 (H/'mapping-receipt.json').write_text(json.dumps(q,indent=2));print(q,flush=True)
if __name__=='__main__':main()
