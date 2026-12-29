from pathlib import Path
from collections import defaultdict,Counter
import json,hashlib,sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).resolve().parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');SRC=R/'dist/willow/willow-wardrobe.glb';EXPECT='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB,KIND,WIDTH
H=lambda b:hashlib.sha256(b).hexdigest();S=lambda p:H(Path(p).read_bytes());digest=lambda x:H(np.ascontiguousarray(x).tobytes())
def J(p):return json.loads(Path(p).read_text())
def dump(p,v):
 with Path(p).open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def cfg():return J(D/'config.json')
def raw(g,i):
 a=g.doc['accessors'][i];assert 'sparse'not in a and not a.get('normalized',False)
 return g._raw(a['bufferView'],a.get('byteOffset',0),a['count'],KIND[a['componentType']],WIDTH[a['type']])
def source():
 assert S(SRC)==EXPECT;m=PosedGLB(SRC);d=m.doc;n,pi,name,z=next(x for x in m.surfaces()if x[0]==cfg()['sourceNodeID']);assert name==cfg()['sourceName']and pi==0
 p={k:raw(m,i)for k,i in z['attributes'].items()};I=raw(m,z['indices']).astype(int).reshape(-1,3);P=p['POSITION'];assert len(P)==len(np.unique(P,axis=0))==12362 and len(I)==24384 and np.isfinite(P).all()and np.array_equal(I,m.triangles(name,z))
 mat=d['materials'][z['material']];assert z['material']==123 and not d.get('textures')and not d.get('images')and 'COLOR_0'in p and not any('Texture'in k or k=='extensions'for k in mat)and not any('Texture'in k for k in mat['pbrMetallicRoughness'])
 return m,{'P':P,'F':I,'raw':p,'material':mat,'primitive':z}
def cut(s,c):
 P=s['P'];F=s['F'];x=P[F].astype(float).mean(1);sel=np.ones(len(F),bool)
 if 'sourceFaceCentroidZMaximumExclusiveM'in c:sel&=x[:,2]<c['sourceFaceCentroidZMaximumExclusiveM']
 if 'sourceFaceCentroidZMinimumExclusiveM'in c:sel&=x[:,2]>c['sourceFaceCentroidZMinimumExclusiveM']
 if 'sourceFaceCentroidYMinimumExclusiveM'in c:sel&=x[:,1]>c['sourceFaceCentroidYMinimumExclusiveM']
 i=np.flatnonzero(sel);a=F[i];v=np.unique(a);inv=np.full(len(P),-1,int);inv[v]=np.arange(len(v));I=inv[a];assert np.array_equal(v[I],a)
 return i,v,I
def topology(P,I):
 e0=np.vstack([I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]]);e,iv,k=np.unique(np.sort(e0,axis=1),axis=0,return_inverse=True,return_counts=True)
 sign=np.bincount(iv,weights=np.where(e0[:,0]<e0[:,1],1,-1));graph=csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(P),)*2);n,l=connected_components(graph,directed=False)
 bd0=e0[k[iv]==1];out=defaultdict(list);inc=defaultdict(list)
 for a,b in bd0:out[int(a)].append(int(b));inc[int(b)].append(int(a))
 vertices=sorted(set(out)|set(inc));degree2=all(len(out[v])==len(inc[v])==1 for v in vertices)
 loops=[];seen=set()
 if degree2:
  for first in vertices:
   if first in seen:continue
   l=[];v=first
   while v not in seen:
    seen.add(v);l.append(v);v=out[v][0]
   assert v==first;loops.append(l)
 t=P[I].astype(float);A=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
 q={'V':len(P),'T':len(I),'E':len(e),'Euler':len(P)-len(e)+len(I),'actualConnectedComponents':int(n),'actualBoundaryEdges':len(bd0),'actualBoundaryDirectedDegree2':degree2,'actualBoundaryLoops':[len(x)for x in loops],'actualNonmanifoldEdges':int((k>2).sum()),'actualSameDirectedInteriorEdges':int(((k==2)&(sign!=0)).sum()),'actualDuplicateFaces':len(I)-len(np.unique(np.sort(I,axis=1),axis=0)),'actualDegenerate3DTriangles':int((A<=cfg()['sourceQual']['minSourceTwiceAreaM2']).sum()),'actualMinimumTwiceAreaM2':float(A.min())}
 return q,e,loops,bd0
def chart_inputs(P,I,loop):
 p=P.astype(float);loop=np.asarray(loop,dtype=int);lengths=np.linalg.norm(p[np.roll(loop,-1)]-p[loop],axis=1)
 assert np.isfinite(lengths).all()and np.all(lengths>0)
 theta=2*np.pi*np.r_[0,np.cumsum(lengths[:-1])]/lengths.sum();c=np.asarray(cfg()['arcBoundaryUVCenter']);rad=cfg()['arcBoundaryUVRadius'];buv=c+rad*np.column_stack([np.cos(theta),np.sin(theta)])
 rawc=np.linalg.norm(np.roll(buv,-1,axis=0)-buv,axis=1)
 r=[];z=[];w=[];tri=p[I]
 for k in range(3):
  i=I[:,k];j=I[:,(k+1)%3];ll=I[:,(k+2)%3];u=tri[:,(k+1)%3]-tri[:,k];v=tri[:,(k+2)%3]-tri[:,k];U=np.linalg.norm(u,axis=1);V=np.linalg.norm(v,axis=1)
  den=U*V+np.einsum('ij,ij->i',u,v);num=np.linalg.norm(np.cross(u,v),axis=1);assert np.all(den>0)and np.all(U>0)and np.all(V>0)and np.all(num>0)
  t=num/den;r.extend([i,i]);z.extend([j,ll]);w.extend([t/U,t/V])
 rr=np.concatenate(r);cc=np.concatenate(z);ww=np.concatenate(w);A=csr_matrix((ww,(rr,cc)),shape=(len(p),)*2);A.sum_duplicates();A.sort_indices()
 assert np.isfinite(A.data).all() and np.all(A.data>0)
 locked=np.zeros(len(p),bool);locked[loop]=True;inter=np.flatnonzero(~locked)
 # All actual ordered graph neighbors must be present in same mean-value adjacency.
 e=np.unique(np.sort(np.vstack([I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]]),axis=1),axis=0);rr2=np.r_[e[:,0],e[:,1]];cc2=np.r_[e[:,1],e[:,0]];g=csr_matrix((np.ones(len(rr2)),(rr2,cc2)),shape=A.shape);g.sort_indices()
 assert np.array_equal(g.indices,A.indices)and np.array_equal(g.indptr,A.indptr)
 return {'loop':loop,'buv':buv,'weightsIndptr':A.indptr,'weightsIndices':A.indices,'weightsData':A.data,'interior':inter,'boundaryLenM':lengths,'boundaryChordUV':rawc}
