"""Direct standard binary actual independent-of-authoring replay; exact
coordinate weld for shared material seams only; report actual geometry separately
from artistic assessment. All dimensions normalized by head H."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parents[1]/'base/qa'))
from strict_crossing_gate import mesh,exact,cross_exact
glb=D/'m5-aperture.glb';p=[];f=[];groups=[];off=0
for j,name in enumerate(['manju_M5_skin','manju_M5_R_optical','manju_M5_L_optical']):
 sha,P,F,_=mesh(glb,name,0);groups.append((P,F));p.append(P);f.append(F+off);off+=len(P)
P=np.vstack(p);F=np.vstack(f);Q,inv=np.unique(P,axis=0,return_inverse=True);I=inv[F];assert len(np.unique(I))==len(Q)
def edges(F):
 e=collections.defaultdict(list)
 for k,t in enumerate(F):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append((k,int(a),int(b)))
 return e
E=edges(I);bd=[k for k,l in E.items()if len(l)==1];bad=[k for k,l in E.items()if len(l)>2 or len(l)==2 and l[0][1:]!=l[1][1:][::-1]]
tri=Q[I];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);a=np.linalg.norm(n,axis=1);assert (a>1e-12).all();n/=a[:,None]
cc=tri.mean(1);cut=len(groups[0][1]);rimangles=[];perRim=[[],[]]
for k,l in E.items():
 if len(l)!=2:continue
 a,b=[v[0]for v in l];turn=float(np.degrees(np.arccos(np.clip(n[a]@n[b],-1,1))))
 if (a<cut)!=(b<cut):rimangles.append(turn);perRim[0 if max(a,b)<cut+len(groups[1][1]) else 1].append(turn)
def stats(p,f):
 e=edges(f);t=p[f];v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);a=np.linalg.norm(v,axis=1);ns=np.divide(v,a[:,None],out=np.zeros_like(v),where=a[:,None]>1e-12)
 rows=[]
 for ids,ls in e.items():
  if len(ls)!=2:continue
  x,y=[w[0]for w in ls];m=p[list(ids)].mean(0)
  if abs(m[0])<.28 and .105<m[1]<.46 and m[2]>.13 and min(a[x],a[y])>1e-12:
   rows.append(float(np.degrees(np.arccos(np.clip(ns[x]@ns[y],-1,1)))))
 return {'edges':len(rows),'medianDeg':float(np.median(rows)),'p95Deg':float(np.percentile(rows,95)),'maxDeg':float(max(rows)),'over40':sum(x>40 for x in rows)}
old=np.load(D/'macro-fit.npz')['high'];of=np.array(json.loads((D/'cage-inspect.json').read_text())['headF'],int);c=np.load(D/'m5-carrier.npz')
cross=exact(Q,I,np.ones(len(I),bool));cx=[len(cross_exact(*groups[0],*g))for g in groups[1:]]
# Verify untouched original triangles by exact original Float32 coordinate row
# tuples in actual GLB, not just a count from the authoring file.
actual=set(tuple(map(tuple,t))for t in Q[I[:cut]])
fixed=sum(tuple(map(tuple,t))in actual for t in c['P'][c['F']])
report={'scope':'Actual standard GLB readback, exact coordinate material seam weld; strict rest head only; not full role or morph. H normalized units. Rim normal turn physical geometric, not stored lighting normals. Spatial same-ROI normal stats different triangulations and not equivalently weighted.','sha256':sha,'actualPrimitives':[{'V':len(g[0]),'T':len(g[1])}for g in groups],'weldedVertices':len(Q),'triangles':len(I),'boundaryEdges':len(bd),'badEdges':len(bad),'euler':len(Q)-len(E)+len(I),'strict':len(cross),'strictBetweenActualSkinAndOptic':cx,'unchangedOriginalTriangleCoordinateTuples':fixed,'physicalRim':[{'edges':len(x),'p95Deg':float(np.percentile(x,95)),'maxDeg':max(x)}for x in perRim],'sameSpatialFrontMidfaceRoi':{'M1':stats(old,of),'M5Uncut':stats(c['P'],c['F']),'M5Final':stats(Q,I)}}
print(json.dumps(report,indent=2))
(D/'m5-actual-readback.json').write_text(json.dumps(report,indent=2)+'\n')
assert len(Q)==2737 and len(I)==5410 and len(bd)==62 and len(bad)==0 and len(cross)==0 and sum(cx)==0 and fixed==5048
