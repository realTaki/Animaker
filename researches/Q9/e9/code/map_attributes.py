"""Actual identical source BVH transfer; same physical skin per duplicated render chart corner."""
import json,hashlib,sys,time
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bary(q,T):
 a,b,c=np.asarray(T,float);v=b-a;w=c-a;r=q-a;vv=v@v;ww=w@w;vw=v@w;den=vv*ww-vw*vw
 assert den>1e-25
 x=(ww*(r@v)-vw*(r@w))/den;y=(vv*(r@w)-vw*(r@v))/den;f=np.clip([1-x-y,x,y],0,1);return f/f.sum()
def component_chart(F,n):
 p=np.arange(n)
 def rt(a):
  while p[a]!=a:p[a]=p[p[a]];a=p[a]
  return a
 for a,b,c in F:
  for u,v in ((a,b),(a,c)):
   u=rt(u);v=rt(v)
   if u!=v:p[v]=u
 return np.unique([rt(a) for a in range(n)],return_inverse=True)[1]
def main():
 d=np.load(R/'source'/'hand-private.npz');P=d['P'];F=d['I'];FR=d['rawI'];Rmap=d['rawToPhysical'];chart=component_chart(FR,len(Rmap));fc=chart[FR[:,0]];assert np.all(chart[FR]==fc[:,None]);assert len(np.unique(fc))==2
 tr=BVHTree.FromPolygons(P.tolist(),F.tolist(),all_triangles=True);by={k:np.flatnonzero(fc==k) for k in np.unique(fc)};trees={k:BVHTree.FromPolygons(P.tolist(),F[ids].tolist(),all_triangles=True) for k,ids in by.items()}
 sourcekeys={tuple(p0.tolist()):i for i,p0 in enumerate(P)};rawfirst={};rawchart={}
 for j0,(a,c) in enumerate(zip(Rmap,chart)):rawfirst.setdefault(int(a),j0);rawchart.setdefault((int(a),int(c)),j0)
 rawkeys=['NORMAL','TEXCOORD_0','COLOR_0','__SKINTONEUNCOVERED','__DRAWING'];rows={}
 for arm in 'AB':
  st=time.monotonic();g=np.load(R/'candidate'/f'{arm}-physical-private.npz');V=g['P'];I=g['I'];m=[];weights=[];dist=[];joint=[];skin=[];sem=[];exact=[]
  for q in V:
   k=sourcekeys.get(tuple(q.tolist()));exact.append(-1 if k is None else k)
   if k is not None:
    ri=rawfirst[k];jj=d['JOINTS_0'][ri];ww=d['WEIGHTS_0'][ri];jface=-1;bc=[1,0,0];dis=0.;semantic=d['semantic'][k]
   else:
    x,n,jface,di=tr.find_nearest(Vector(q.tolist()));assert jface is not None;bc=bary(np.asarray(x),P[F[jface]]);dis=float(np.linalg.norm(bc@P[F[jface]].astype(float)-q));semantic=bc@d['semantic'][F[jface]]
    r0=FR[jface];sums={}
    for r,w in zip(r0,bc):
     for jj0,ww0 in zip(d['JOINTS_0'][r],d['WEIGHTS_0'][r]):
      sums[int(jj0)]=sums.get(int(jj0),0.)+float(ww0)*w
    z=sorted(sums.items(),key=lambda a:(-a[1],a[0]))[:4];jj=np.zeros(4,np.uint16);ww=np.zeros(4,np.float32);jj[:len(z)]=[a for a,b in z];ww[:len(z)]=[b for a,b in z];ww/=ww.sum()
   joint.append(jj);skin.append(ww);m.append(jface);weights.append(bc);dist.append(dis);sem.append(semantic)
  joint=np.asarray(joint,np.uint16);skin=np.asarray(skin,np.float32);sem=np.asarray(sem,float);exact=np.asarray(exact,int)
  # Source chart from actual nearest face-centroid, per-corner source chart BVH to avoid interpolation across texture seam.
  rmap=[];rf=[];lookup={};out={k:[] for k in rawkeys};cf=[]
  for f in I:
   q=V[f].mean(0);x,n,ff,di=tr.find_nearest(Vector(q.tolist()));c=int(fc[ff]);cf.append(c);poly=[]
   for v in f:
    k=(int(v),c);r=lookup.get(k)
    if r is None:
     r=len(rmap);lookup[k]=r;rmap.append(int(v));src=rawchart.get((int(exact[v]),c))
     if src is not None:
      for a in rawkeys:out[a].append(d[a][src])
     else:
      x,n,ff,di=trees[c].find_nearest(Vector(V[v].tolist()));t=int(by[c][ff]);w=bary(np.asarray(x),P[F[t]])
      for a in rawkeys:
       z=w@d[a][FR[t]].astype(float)
       if a=='NORMAL':z=z/max(np.linalg.norm(z),1e-20)
       out[a].append(z)
    poly.append(r)
   rf.append(poly)
  rmap=np.asarray(rmap,int);rf=np.asarray(rf,int);out={k:np.asarray(v,np.float32) for k,v in out.items()};out.update(POSITION=V[rmap],JOINTS_0=joint[rmap],WEIGHTS_0=skin[rmap])
  assert np.array_equal(rmap[rf],I) and np.all(np.isfinite(out['NORMAL'])) and np.max(abs(skin.sum(1)-1))<1e-6
  cuff=g['cuff'];assert np.all(exact[cuff]>=0) and np.array_equal(V[cuff],P[exact[cuff]])
  for v in cuff:
   ri=rawfirst[exact[v]];assert np.array_equal(joint[v],d['JOINTS_0'][ri]) and np.array_equal(skin[v],d['WEIGHTS_0'][ri])
  file=R/'candidate'/f'{arm}-transfer-private.npz';np.savez_compressed(file,renderToPhysical=rmap,renderI=rf,physicalJoint=joint,physicalWeight=skin,semantic=sem,exactSourcePhysicalIDs=exact,sourceFace=np.asarray(m),sourceBary=np.asarray(weights),sourceChart=np.asarray(cf),**out)
  rows[arm]=dict(actualPhysicalV=len(V),actualPhysicalT=len(I),actualRenderV=len(rmap),sourceExactPhysicalCount=int((exact>=0).sum()),sourceChartCount=len(np.unique(cf)),transferredNativeChannels=list(out),sourceRestTransferMeanMm=float(np.mean(dist)*1000),sourceRestTransferMaxMm=float(np.max(dist)*1000),weightSumMaxError=float(np.max(abs(skin.sum(1)-1))),exactSourceCuffSkin=True,renderPhysicalDirectedFacesExact=True,transferSHA256=sha(file),seconds=time.monotonic()-st)
 (R/'candidate'/'transfer-receipt.json').write_text(json.dumps(rows,indent=2));print(rows,flush=True)
if __name__=='__main__':main()
