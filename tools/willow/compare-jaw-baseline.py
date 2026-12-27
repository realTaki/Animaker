"""Scope guard using actual exported assets, not an assumption based on
authoring cage IDs. All old facial and neck seam boundaries and unrelated
meshes/animation channels must survive the lower-face sculpt."""
from pathlib import Path
import sys,numpy as np,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB
a,b=(GLB(p) for p in sys.argv[1:3]);head='Explicit low polygon head';jaw='Fixed mandibular ink'
def parts(g,n):
 s=g.node(n);p=g.doc['meshes'][s['mesh']]['primitives'][0]
 q={k:g.values(v)for k,v in p['attributes'].items()};q['indices']=g.values(p['indices'])
 for i,t in enumerate(p.get('targets',[])):
  for k,v in t.items():q[f't{i}:{k}']=g.values(v)
 return q
A={n['name'] for n in a.doc['nodes'] if 'mesh'in n};B={n['name'] for n in b.doc['nodes'] if 'mesh'in n};assert B-A=={jaw} and not A-B
for n in A-{head}:assert parts(a,n)==parts(b,n),n
x,y=parts(a,head),parts(b,head)
assert y.keys()-x.keys()=={'COLOR_0'} and not x.keys()-y.keys()
for k in ('TEXCOORD_0','indices','JOINTS_0','WEIGHTS_0'):assert x[k]==y[k],k
f=np.asarray(x['indices']).reshape(-1,3);e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);e.sort(1);u,c=np.unique(e,axis=0,return_counts=True);bd=np.unique(u[c==1])
assert len(bd)==344
P,Q=np.asarray(x['POSITION']),np.asarray(y['POSITION'])
assert np.array_equal(P[:,1:],Q[:,1:]),'Low jaw edit must not move the old neck weights or profile depth'
moved=np.any(P!=Q,axis=1)
N=lambda t:np.cross(t[f[:,1]]-t[f[:,0]],t[f[:,2]]-t[f[:,0]])
n0,n1=N(P),N(Q);affected=moved[f].any(1)
assert affected.any()
v=np.linalg.norm(n0[affected],axis=1)*np.linalg.norm(n1[affected],axis=1)
assert (v>1e-24).all() and ((n0[affected]*n1[affected]).sum(1)/v>0).all(),'Changed proper jaw triangles may not fold'

for k in ('POSITION','t0:POSITION','t1:POSITION','t2:POSITION'):assert np.array_equal(np.asarray(x[k])[bd],np.asarray(y[k])[bd]),k
def clips(g):
 out={}
 for an in g.doc['animations']:
  for h in an['channels']:
   t=h['target'];n=g.doc['nodes'][t['node']]['name'];v=an['samplers'][h['sampler']]
   out[an['name'],n,t['path']]=(g.values(v['input']),g.values(v['output']),v.get('interpolation','LINEAR'))
 return out
old,new=clips(a),clips(b);assert all(new.get(k)==v for k,v in old.items())
add=set(new)-set(old);assert len(add)==5 and all(k[1:]==(jaw,'weights')for k in add)
colors=np.asarray(y['COLOR_0']);pos=np.asarray(y['POSITION'])
assert np.isfinite(colors).all() and (colors>=0).all() and (colors<=1).all() and np.array_equal(colors[pos[:,1]>1.495],np.ones_like(colors[pos[:,1]>1.495]))
assert (colors<1).any()
print(json.dumps({'oldAssetSHA':hashlib.sha256(a.raw).hexdigest(),'newAssetSHA':hashlib.sha256(b.raw).hexdigest(),'identicalOldMeshes':len(A)-1,'actualBoundariesExactWithMorphs':len(bd),'oldAnimationChannelsExact':len(old),'newJawAnimationChannels':len(add),'realHeadPigmentVertices':int(np.any(colors<1,axis=1).sum())},indent=2))
