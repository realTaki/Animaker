"""Actual Blender CPU geometry-only QEM and shared exact BVH attribute transfer map."""
import bpy,sys,json,hashlib,time
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bary(q,t):
 a,b,c=np.asarray(t,float);v=b-a;w=c-a;r=q-a;vv=v@v;ww=w@w;vw=v@w;den=vv*ww-vw*vw
 if den<=1e-25:raise ValueError('degenerate source mapping triangle')
 x=(ww*(r@v)-vw*(r@w))/den;y=(vv*(r@w)-vw*(r@v))/den
 k=np.clip([1-x-y,x,y],0,1);return k/np.sum(k)
def main():
 d=np.load(R/'source'/'source-private.npz');P=d['P'];F=d['I'];tree=BVHTree.FromPolygons(P.tolist(),F.astype(int).tolist(),all_triangles=True)
 bpy.ops.wm.read_factory_settings(use_empty=True)
 m=bpy.data.meshes.new('Exact_actual_R194_head');m.from_pydata(P.tolist(),[],F.astype(int).tolist());m.update();o=bpy.data.objects.new('A_geometry_only',m);bpy.context.collection.objects.link(o);bpy.context.view_layer.objects.active=o;o.select_set(True)
 mod=o.modifiers.new('Fixed_ratio_ordinary_QEM','DECIMATE');mod.decimate_type='COLLAPSE';mod.ratio=.25;mod.use_collapse_triangulate=True
 st=time.monotonic();deps=bpy.context.evaluated_depsgraph_get();new=o.evaluated_get(deps).to_mesh();new.calc_loop_triangles();A=np.asarray([list(x.co) for x in new.vertices],np.float32);AI=np.asarray([list(t.vertices) for t in new.loop_triangles],int);elapsed=time.monotonic()-st
 o.evaluated_get(deps).to_mesh_clear()
 B=P[:2240].copy();BI=d['lowI'].astype(int)
 # Common exact source vertex fast-path, deterministic minimum ID on equal coordinate collisions.
 lookup={}
 for i,x in enumerate(P):lookup.setdefault(tuple(x.tolist()),i)
 # Common anchor triangle adjacency for exact vertex identity.
 first=np.full(len(P),-1,int)
 for j,tr in enumerate(F):
  for i in tr:
   if first[i]<0:first[i]=j
 out=R/'reduced';out.mkdir(exist_ok=False)
 result={'sourceReceiptSHA256':sha(R/'source'/'source-receipt.json'),'blenderVersion':bpy.app.version_string,'A_modifier':{'mode':'COLLAPSE','ratio':.25,'triangulate':True,'vertexgroups':None,'secs':elapsed},'arms':{}}
 for arm,V,I in [('A',A,AI),('B',B,BI)]:
  trs=[];weights=[];dist=[];exactIDs=[];t=time.monotonic()
  for x in V:
   ix=lookup.get(tuple(x.tolist()))
   if ix is not None:
    ti=first[ix];tr=F[ti];w=(tr==ix).astype(float);dist.append(0.);exactIDs.append(ix)
   else:
    p,n,ti,dd=tree.find_nearest(Vector(x.tolist()))
    if ti is None:raise ValueError('BVH miss')
    w=bary(np.asarray(p,float),P[F[ti]]);dist.append(float(np.linalg.norm(w@P[F[ti]].astype(float)-x)));exactIDs.append(-1)
   trs.append(int(ti));weights.append(w)
  q=out/f'{arm}-private.npz';np.savez_compressed(q,P=V,I=I,sourceTriangle=np.asarray(trs),bary=np.asarray(weights),sourceExactVertex=np.asarray(exactIDs))
  result['arms'][arm]=dict(V=len(V),T=len(I),exactSourceVertices=int(np.count_nonzero(np.asarray(exactIDs)>=0)),sourceProjectionDistanceMeanMm=float(np.mean(dist)*1000),sourceProjectionDistanceMaxMm=float(np.max(dist)*1000),mappingSeconds=time.monotonic()-t,sha256=sha(q))
 print(result);(out/'receipt.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
