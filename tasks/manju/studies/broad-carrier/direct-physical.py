"""Actual GLB direct binary and physical checks; actual quadrilateral topology."""
from pathlib import Path
import sys,os,json,hashlib,struct,collections
import numpy as np
D=Path(__file__).parent;R=Path(os.environ.get('ANIMA_REPO','/home/ubuntu/animaker-migration62/consolidated-role-worktree'));sys.path.insert(0,str(R/'base/qa'))
from strict_crossing_gate import exact
def glb(p):
 b=Path(p).read_bytes();l=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+l]);raw=b[28+l:]
 def arr(i):
  a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];dtype=np.dtype({5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
  return np.ndarray((a['count'],n),dtype,buffer=raw,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',n*dtype.itemsize),dtype.itemsize)).copy()
 return j,arr
def read(p):
 j,a=glb(p);pr=j['meshes'][0]['primitives'][0];return a(pr['attributes']['POSITION']).astype(float),a(pr['indices']).reshape(-1,3).astype(int),a(pr['attributes']['NORMAL']).astype(float)
def analyze(p,Q):
 V,F,N=read(p);q=np.array(Q,int);assert np.array_equal(F,q[:,[0,1,2,0,2,3]].reshape(-1,3))
 E=collections.defaultdict(list)
 for i,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):E[tuple(sorted((int(a),int(b))))].append((i,int(a),int(b)))
 wrong=[e for e,adj in E.items()if len(adj)>2 or len(adj)==2 and adj[0][1:]==adj[1][1:]]
 boundary=[e for e,v in E.items()if len(v)==1];dd=collections.Counter(i for e in boundary for i in e)
 assert all(v==2 for v in dd.values())
 Fnorm=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);A=np.linalg.norm(Fnorm,axis=1)/2;norm=Fnorm/(2*A[:,None]);edges=[];deg=[];loc=[]
 for e,adj in E.items():
  if len(adj)==2:
   a,b=adj[0][0],adj[1][0];edges.append(e);loc.append(V[list(e)].mean(0));deg.append(np.degrees(np.arccos(np.clip(np.dot(norm[a],norm[b]),-1,1))))
 deg=np.array(deg);loc=np.array(loc);edges=np.array(edges)
 # True facet normal angle all, forehead, cheek, underside/neck; not shader N.
 reg={"all":np.ones(len(deg),bool),"forehead":(loc[:,1]>.45)&(loc[:,2]>.20),"cheek":(loc[:,1]>.13)&(loc[:,1]<.45)&(loc[:,2]>.14)&(abs(loc[:,0])>.09),"posterior":(loc[:,2]<-.15)&(loc[:,1]>.12),"chinThroat":(loc[:,1]<.13)&(loc[:,1]>-.03)&(loc[:,2]>.04)}
 Dg={}
 for k,m in reg.items():
  Dg[k]={'edges':int(m.sum()),'p95Degrees':float(np.percentile(deg[m],95)) if m.any()else None,'maxDegrees':float(deg[m].max()) if m.any()else None,'above40':int((deg[m]>40).sum())}
 cross=exact(V,F,np.ones(len(F),bool))
 return {'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest(),'actualV':len(V),'actualT':len(F),'edges':len(E),'Euler':len(V)-len(E)+len(F),'boundaryEdges':len(boundary),'wrongOrNonmanifold':len(wrong),'strictNoncoplanarPairs':len(cross),'strictWitnessesFirst30':cross[:30].tolist(),'degenerate':int((A<1e-14).sum()),'minTriangleAreaH2':float(A.min()),'facetNormalAngles':Dg,'maxAngleWitnesses':[{'edge':edges[k].tolist(),'posH':loc[k].tolist(),'degrees':float(deg[k])} for k in np.argsort(deg)[-10:][::-1]],'finiteStoredNormals':bool(np.isfinite(N).all()),'scope':'true indexed physical triangles; no continuous/swept claim'}
if __name__=='__main__':
 z=np.load(D/'native-mesh.npz');out={}
 for k,p,q in [('low',D/'native-low.glb',z['lowQ']),('CC1',D/'native-cc1.glb',z['evalQ'])]:
  x=analyze(p,q);out[k]=x;print(k,x['actualV'],x['actualT'],x['strictNoncoplanarPairs'],x['wrongOrNonmanifold'],x['degenerate'],x['facetNormalAngles'],flush=True)
 (D/'physical-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
