"""Non-reconstructive comparison of three actual previously authorized HJT
Girl-family source heads. Read exact private source arrays, emit only
aggregate topology/ratios/overlapping-region counts. No source geometry,
individual landmarks, coordinate or index arrays, textures or model export."""
from pathlib import Path
import argparse,hashlib,json,collections
import numpy as np
from scipy.spatial import cKDTree
SHA={'Lumine':'6f581a11e189239ff68a89d7f05bc49cb6e0e4dfb4424441574de4494e9f398b','Barbara':'b3638c9297505754acc14c1e8dbc281938b9fc1dc99445552a30b02b11e17613','Ayaka':'58b6eedd761bc1e635b96cfbdeb334e27d1401135a001b1f1f047af6519cb928'}
def arrays(o):return np.asarray(o.get('vertices',o.get('P',o.get('V'))),float),np.asarray(o.get('triangles',o.get('I',o.get('F'))),int)
def edges(f):
 e=collections.defaultdict(list)
 for k,t in enumerate(f):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append(k)
 return e
def boundary(e):
 adj=collections.defaultdict(set)
 for (a,b),l in e.items():
  if len(l)==1:adj[a].add(b);adj[b].add(a)
 bad=sum(len(x)!=2 for x in adj.values());loops=[]
 while adj:
  todo=[next(iter(adj))];s=set()
  while todo:
   a=todo.pop()
   if a in s:continue
   s.add(a);todo.extend(adj[a])
  loops.append(s)
  for a in s:del adj[a]
 return loops,bad
def comps(p,i):
 q,inv=np.unique(p,axis=0,return_inverse=True);f=inv[i];pa=np.arange(len(q))
 def root(x):
  while pa[x]!=x:pa[x]=pa[pa[x]];x=pa[x]
  return x
 for a,b,c in f:pa[root(b)]=root(a);pa[root(c)]=root(a)
 rr=np.array([root(k)for k in f[:,0]]);out=[]
 for r,n in collections.Counter(rr).most_common():
  t=f[rr==r];u=np.unique(t);mp=np.full(len(q),-1,int);mp[u]=np.arange(len(u));out.append((q[u],mp[t]))
 return out
def component(p,f):
 e=edges(f);l,b=boundary(e);return {'weldedV':len(p),'T':len(f),'E':len(e),'Euler':len(p)-len(e)+len(f),'boundaryConnectedComponentSizes':sorted(map(len,l)),'nonmanifoldEdgesAfterExactPositionWeld':sum(len(x)>2 for x in e.values()),'boundaryNonCycleVertices':b}
def normal(p,f):
 t=p[f];v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);a=np.linalg.norm(v,axis=1);return np.divide(v,a[:,None],out=np.zeros_like(v),where=a[:,None]>0)
def collar(A,B):
 p,f=A;q,g=B;e=edges(f);j=edges(g);d,m=cKDTree(q).query(p);z,k=cKDTree(p).query(q);mp={i:int(v)for i,v in enumerate(m)if d[i]<1e-5 and k[v]==i and z[v]<1e-5};SE=[(u,tuple(sorted((mp[u[0]],mp[u[1]]))))for u in e if all(a in mp for a in u)and tuple(sorted((mp[u[0]],mp[u[1]])))in j]
 faceMap={tuple(sorted(t)):i for i,t in enumerate(g)};tp=[(i,faceMap[tuple(sorted(mp[x]for x in t))])for i,t in enumerate(f)if all(x in mp for x in t) and tuple(sorted(mp[x]for x in t))in faceMap]
 n=normal(p,f);nz=normal(q,g);angles=np.asarray([np.degrees(np.arccos(np.clip(n[i]@nz[a],-1,1)))for i,a in tp])
 # Exact-position component classification above; .01mm mutual matching
 # across separate material objects handles import rounding. These are
 # near-coincident mapped triangles, not a physical welded seam or topology copy.
 eA=set(v for x,l in e.items()if len(l)==1 for v in x);eB=set(v for x,l in j.items()if len(l)==1 for v in x)
 L,_=boundary(e);M,_=boundary(j);rimA=next(a for a in L if len(a)==48);rimB=next(a for a in M if len(a)==50)
 rimdist=cKDTree(q[list(rimB)]).query(p[list(rimA)])[0]
 return {'mutualPositionsWithin01mm':len(mp),'mappedEdges':len(SE),'coincidentMappedTriangles':len(tp),'physicalMatchedTriangleNormalP95Deg':float(np.percentile(angles,95)),'boundaryToInterior':sum(i in eA and a not in eB for i,a in mp.items()),'interiorToBoundary':sum(i not in eA and a in eB for i,a in mp.items()),'boundaryToBoundaryVertex':sum(i in eA and a in eB for i,a in mp.items()),'commonBoundaryEdges':sum(len(e[u])==len(j[v])==1 for u,v in SE),'actualFace48RimToEye50OuterRimMatchesWithin01mm':int((rimdist<1e-5).sum()),'actualFace48RimToEye50OuterRimMedianMm':float(np.median(rimdist)*1000),'allMainFace48BoundaryNearEyeComponentWithin01mm':sum(d[i]<1e-5 for i in rimA),'allMainEye50BoundaryNearFaceComponentWithin01mm':sum(z[i]<1e-5 for i in rimB)}
def width_at(p,f,h,origin,H):
 e=np.asarray(list(edges(f)));t=p[e];yy=origin+h*H;den=t[:,1,2]-t[:,0,2];m=(t[:,:,2].min(1)<=yy)&(t[:,:,2].max(1)>=yy)&(abs(den)>1e-12);x=t[m,0]+((yy-t[m,0,2])/den[m])[:,None]*(t[m,1]-t[m,0]);return float(np.ptp(x[:,0])/H),float(x[:,1].min())
def main():
 ap=argparse.ArgumentParser()
 for key in SHA:ap.add_argument('--'+key.lower(),required=True,type=Path)
 a=ap.parse_args();out={'scope':'Actual private three sampled Genshin/HJT Girl-family visible source face shells, no global identity/family claim. Exact within-object positional weld for classification only; separate modules matched in common world coordinates at .01mm, not physical collision-free weld. Aggregate only, no source geometry/IDs. Source visible face shell open, not full cranial head.','coordinateFrame':'actual source world metres, +Z up / -Y front','assets':{}}
 primary=None
 for name,h in SHA.items():
  path=getattr(a,name.lower());assert hashlib.sha256(path.read_bytes()).hexdigest()==h
  o={x['name']:x for x in json.loads(path.read_text())};A=arrays(o['Face']);B=arrays(o['Face_Eye']);aa=comps(*A);bb=comps(*B);p,f=aa[0];q,g=bb[0];H=float(np.ptp(p[:,2]));origin=float(p[:,2].min());tip=p[p[:,1].argmin()]
  widths={str(y):width_at(p,f,y,origin,H)[0]for y in [.08,.15,.25,.36,.5,.7,.85]}
  mouthFront=width_at(p,f,.15,origin,H)[1]
  hobj=next(v for k,v in o.items()if k.startswith('Body'));hp,hf=arrays(hobj);mat=hobj.get('triMaterial',hobj.get('mat'))
  if mat is not None:
   mats=hobj.get('materialNames',hobj.get('material_names'));idx=next(i for i,n in enumerate(mats)if n.endswith('_Mat_Hair'));hf=hf[np.asarray(mat)==idx]
  hc=comps(hp,hf);iris=[t for t in hc if len(t[0])==41 and len(t[1])==60 and abs(t[0][:,0].mean())<.35*H and origin<t[0][:,2].mean()<origin+H];assert len(iris)==2
  ia=np.mean([np.ptp(t,axis=0)/H for t,_ in iris],axis=0);isep=abs(iris[0][0][:,0].mean()-iris[1][0][:,0].mean())/H
  r={'sourceArraysSHA256':h,'FaceRawV':len(A[0]),'FaceRawT':len(A[1]),'FaceEyeRawV':len(B[0]),'FaceEyeRawT':len(B[1]),'FaceComponents':[component(*s)for s in aa],'FaceEyeComponents':[component(*s)for s in bb],'visibleFaceHeightMm':H*1000,'visibleMainFaceWidthOverH':float(np.ptp(p[:,0])/H),'visibleMainFaceDepthSpanOverH':float(np.ptp(p[:,1])/H),'fullBinocularModuleWidthOverH':float(np.ptp(q[:,0])/H),'fullBinocularModuleHeightOverH':float(np.ptp(q[:,2])/H),'noseAnteriorMaximumHeightOverH':float((tip[2]-origin)/H),'noseFrontRelativeToLowerFaceProfile15PercentH':float((mouthFront-tip[1])/H),'mainFaceWidthsAtNormalizedHeight':widths,'actualIrisBasePerSideTriangles':60,'actualIrisBaseMeanWidthDepthHeightOverH':ia.tolist(),'actualIrisBaseCenterSeparationOverH':float(isep),'sharedAnnularCollar':collar(aa[0],bb[0])}
  if primary is None:primary=(p,q)
  else:
   scores={}
   for k,v,w in [('Face',p,primary[0]),('FaceEye',q,primary[1])]:
    d=cKDTree(w).query(v)[0]*1000;e=cKDTree(v).query(w)[0]*1000;scores[k]={'candidateToLuminePctWithin01mm':float(100*np.mean(d<=.01)),'LumineToCandidatePctWithin01mm':float(100*np.mean(e<=.01)),'candidateToLumineP95Mm':float(np.percentile(d,95)),'LumineToCandidateP95Mm':float(np.percentile(e,95))}
   r['againstLumine']=scores
  out['assets'][name]=r
 print(json.dumps(out,indent=2,sort_keys=True,default=lambda x:x.item()))
if __name__=='__main__':main()

