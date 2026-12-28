"""Local semantic ear edit on actual B GLB rest positions, no new model.
Exact shared boundary and all other primitive points immobile."""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import sys,os,json,hashlib
D=Path(__file__).parent
sys.path.insert(0,str(Path(os.environ.get('E13_REPO','/home/ubuntu/animaker-migration62/consolidated-role-worktree'))/'base/qa'))
from strict_crossing_gate import exact
from glb_io import GLB
z=np.load(D/'B-anatomy.npz');g=GLB(D/'B-modular-bare.glb')
spec=json.loads((D/'B-parts.json').read_text())['parts']
P=z['P'].astype(float);F=np.vstack([z[x['name']] for x in spec]);labels=np.concatenate([np.full(len(z[x['name']]),x['name'],dtype=object) for x in spec])
for x in spec:
 name=x['name'];n0=name if not name.startswith('globe_') else name.rsplit('_',1)[0]
 i=next(i for i,n in enumerate(g.j['nodes']) if n.get('name')==n0)
 j=1 if name.startswith('globe_')and name.endswith('_back') else 0
 pr=g.j['meshes'][g.j['nodes'][i]['mesh']]['primitives'][j]
 ids=np.unique(z[name]);assert np.array_equal(g.arr(pr['attributes']['POSITION']).astype(float),P[ids])
 assert np.array_equal(ids[g.arr(pr['indices']).reshape(-1,3)],z[name])
r=z['ear_R'];ids=np.unique(r);shared=np.intersect1d(ids,np.unique(F[labels!='ear_R']))
edges=np.unique(np.sort(np.vstack([r[:,[0,1]],r[:,[1,2]],r[:,[2,0]]]),axis=1),axis=0)
a,b=np.searchsorted(ids,edges).T;w=np.linalg.norm(P[edges[:,0]]-P[edges[:,1]],axis=1)
M=coo_matrix((np.r_[w,w],(np.r_[a,b],np.r_[b,a])),shape=(len(ids),len(ids))).tocsr()
distance=dijkstra(M,indices=np.searchsorted(ids,shared),min_only=True)
assert np.all(np.isfinite(distance))
t=np.minimum(1,distance/(.06));fall=t*t*(3-2*t)
# Positive outward sign taken from actual right ear position, not guessed global mirror.
sign=np.sign(np.median(P[ids,0]));direction=np.array([sign,0.,0.])
p=P.copy();p[ids]+=.006*fall[:,None]*direction
p[shared]=P[shared]
changed=np.any(p!=P,axis=1);assert not changed[np.unique(F[labels!='ear_R'])].any()
ch=np.any(changed[F],axis=1);pairs=exact(p,F,ch)
v0=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);v1=np.cross(p[F[:,1]]-p[F[:,0]],p[F[:,2]]-p[F[:,0]])
dot=np.sum(v0*v1,axis=1)/(np.linalg.norm(v0,axis=1)*np.linalg.norm(v1,axis=1))
rec=dict(glbSHA256=hashlib.sha256((D/'B-modular-bare.glb').read_bytes()).hexdigest(),component='ear_R',earVertices=len(ids),fixedActualSharedRim=len(shared),actualMovedPoints=int(changed.sum()),actualChangedFaces=int(ch.sum()),maxDeltaH=float(np.linalg.norm(p-P,axis=1).max()),maxOtherDeltaH=float(np.linalg.norm(p[np.unique(F[labels!='ear_R'])]-P[np.unique(F[labels!='ear_R'])],axis=1).max()),newStrictPairs=len(pairs),minChangedNormalDot=float(dot[ch].min()),newDegenerate=int(((np.linalg.norm(v1,axis=1)<1e-14)&(np.linalg.norm(v0,axis=1)>=1e-14)).sum()),scope='Actual direct neutral GLB geometry verified against authoring IDs. Bounded one-ear local edit, no new aesthetic candidate or exported pose; original B remains immutable.')
(D/'B-ear-edit-audit.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec)
