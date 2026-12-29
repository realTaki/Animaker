"""Extract exact native PILOT authored strand charts from the old presentation GLB.
Re-sample actual existing source grids (both surfaces together), not generated
test distortion or generic QEM. This is a prior-assisted alternative."""
from pathlib import Path
import sys,json,hashlib,collections,time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).parent;R=Path(sys.argv[1]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=R/'tasks/pilot/exports/presentation-r212-r216.glb'
assert sha(s)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
g=PosedGLB(s);q=[p for p in g.parts()if p.name=='Hair/0'][0];node,_,_,pr=next(a for a in g.surfaces()if a[2]=='Hair/0');P=q.points;F=q.triangles
at=pr['attributes'];local=g.array(at['POSITION']);N=g.array(at['NORMAL']);uv=g.array(at['TEXCOORD_1']);draw=g.array(at['__DRAWING']);uv0=g.array(at['TEXCOORD_0'])
# Source native skin transform inverse-transpose (actual world rest, not assuming HEAD scale).
place=g.world();sk=g.doc['skins'][g.nodes[node]['skin']];move=np.array([place[j]for j in sk['joints']])@g.array(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
j=g.array(at['JOINTS_0']).astype(int);w=g.array(at['WEIGHTS_0']).astype(float);m=np.einsum('vj,vjab->vab',w/w.sum(1,keepdims=True),move[j])
# Transform authored normals by exact same skin linear map. Source GLB already uses native atlas.
N=np.einsum('vab,vb->va',np.linalg.inv(m[:,:3,:3]).transpose(0,2,1),N);N=N/np.maximum(1e-20,np.linalg.norm(N,axis=1,keepdims=True))
a=F.ravel();b=np.roll(F,-1,axis=1).ravel();n,l=connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(len(P),len(P))).tocsr(),directed=False)
cross=np.rint(draw[:,0]*50000).astype(int);charts={};walls={};receipt=[]
for i in range(n):
 ix=np.flatnonzero(l==i);f=F[l[F[:,0]]==i];cs=np.unique(cross[ix])
 if len(cs)==1:
  walls[i]={'ids':ix,'F':f,'c':int(cs[0])};continue
 assert len(ix)%len(cs)==0
 # Each column is one path through actual native chart halfedges.
 r=len(ix)//len(cs);grid=np.zeros((r,len(cs)),int)
 for z,c in enumerate(cs):
  ids=set(ix[cross[ix]==c].tolist());adj={j:set()for j in ids}
  for t in f:
   v=[int(j)for j in t if j in ids]
   if len(v)==2:adj[v[0]].add(v[1]);adj[v[1]].add(v[0])
   assert len(v)<3
  assert len(ids)==r and sorted(map(len,adj.values()))==[1,1]+[2]*(r-2),(i,z,r,collections.Counter(map(len,adj.values())))
  ends=[j for j in ids if len(adj[j])==1];start=max(ends,key=lambda j:(P[j,1],-j));path=[start]
  while len(path)<r:
   nxt=adj[path[-1]]-set(path)
   assert len(nxt)==1;path.append(nxt.pop())
  grid[:,z]=path
 # All actual source faces must correspond to two source triangles per grid cell.
 mp={int(v):(x,y)for (x,y),v in np.ndenumerate(grid)}
 signs=[];cell=collections.Counter()
 for t in f:
  q=np.asarray([mp[int(v)]for v in t],float);pt=q.min(0).astype(int);assert np.max(np.ptp(q,axis=0))==1,(i,t,q)
  cell[tuple(pt)]+=1;v=q[1:]-q[0];signs.append(np.sign(np.linalg.det(v)))
 assert len(f)==2*(r-1)*(len(cs)-1) and set(cell.values())=={2} and len(set(signs))==1
 charts[i]={'grid':grid,'F':f,'sign':int(signs[0]),'cross':cs,'sourceUVRange':[float(uv0[ix,0].min()),float(uv0[ix,0].max())]}
 receipt.append({'i':i,'rows':r,'cols':len(cs),'sign':signs[0],'T':len(f),'uv':charts[i]['sourceUVRange']})
print('native chart qualification',len(charts),len(walls),'triangles',sum(len(c['F'])for c in charts.values())+sum(len(c['F'])for c in walls.values()))
# Source creator build emits paired outer/inner sheets sequentially (raw F component order).
pairs=[];keys=list(charts);assert len(keys)%2==0
for a,b in zip(keys[::2],keys[1::2]):
 A,B=charts[a],charts[b];assert A['grid'].shape==B['grid'].shape and A['sign']==-B['sign'] and np.array_equal(A['cross'],B['cross']) and abs(B['sourceUVRange'][0]-A['sourceUVRange'][0]-50)<.005
 # source top-bottom pair coordinates correspond verified physical near each other.
 d=np.linalg.norm(P[A['grid']]-P[B['grid']],axis=-1)
 assert d.max()<.018,(a,b,d.max())
 pairs.append((a,b));print(a,b,A['grid'].shape,'sourceUV',A['sourceUVRange'],'paired.maxmm',round(d.max()*1000,2))
# Side walls should map physically to one matching native pair outer+inner edge.
# Actual stored local positions match because boundary was duplicated for pigment.
pairWalls={a:[]for a,b in pairs}
for z,w in walls.items():
 matches=[]
 for a,b in pairs:
  k=0 if w['c']<0 else -1
  ids=np.r_[charts[a]['grid'][:,k],charts[b]['grid'][:,k]]
  lookup={tuple(local[v]):v for v in ids}
  if all(tuple(local[v])in lookup for v in w['ids']):matches.append((a,b,k,ids,lookup))
 assert len(matches)==1,(z,[(a,b)for a,b,*_ in matches])
 a,b,k,ids,lookup=matches[0]
 pairWalls[a].append({'id':z,'side':k,'wallIDs':w['ids'],'F':w['F'],'lookup':lookup})
 print('wall',z,'pair',a,b,'side',k,'T',len(w['F']))
if __name__=='__main__':
 (D/'stage/prior-hair-chart-qualification.json').write_text(json.dumps({'sourceSHA':sha(s),'charts':receipt,'pairs':pairs,'wallIDs':list(walls),'sourceT':len(F),'sourceV':len(P),'textureUV':'real source TEXCOORD_1'},indent=2))
