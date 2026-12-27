"""Verify an additive role expression checkpoint preserves the old asset.
The old glTF weight samplers gain explicit zero columns for new morph slots;
compare semantics by named target, not raw flattened output length.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB
a,b=(GLB(p)for p in sys.argv[1:3])
def named(g):return {v['name']:v for v in g.doc['nodes']if 'mesh'in v}
def parts(g,n):
 v=g.node(n);p=g.doc['meshes'][v['mesh']]['primitives'][0];targets=g.sample(n,0)['morphs']or []
 return {**{k:g.values(i)for k,i in p['attributes'].items()},'indices':g.values(p['indices'])}, {key:{k:g.values(i)for k,i in target.items()}for key,target in zip(targets,p.get('targets',[]))},g.doc['materials'][p['material']]
N,M=named(a),named(b);assert N.keys()==M.keys()
# Retain actual node transforms and named inverse-bind data, even if glTF
# accessor indices change as the new morph arrays are appended.
def trs(g):
 return {n['name']:(n.get('translation'),n.get('rotation'),n.get('scale'),n.get('matrix'))for n in g.doc['nodes']}
assert trs(a)==trs(b)
def binding(g,n):
 d=g.doc['skins'][g.node(n)['skin']];A=g.doc['accessors'][d['inverseBindMatrices']];assert A['type']=='MAT4' and A['componentType']==5126
 v=g.doc['bufferViews'][A['bufferView']];off=v.get('byteOffset',0)+A.get('byteOffset',0);stride=v.get('byteStride',64)
 return ([g.doc['nodes'][i]['name']for i in d['joints']],tuple(bytes(g.bin[off+stride*i:off+stride*i+64])for i in range(A['count'])))
assert all(binding(a,n)==binding(b,n)for n in N)

changed=[]
for n in N:
 x,tx,m=parts(a,n);y,ty,k=parts(b,n);assert x==y and m==k,n
 assert all(ty[t]==v for t,v in tx.items()),n
 extra=set(ty)-set(tx)
 if extra:
  assert extra=={'CalmGaze'},(n,extra)
  changed.append(n);assert set(ty['CalmGaze'])=={'POSITION','NORMAL'}
assert len(changed)==19
def semantic(g,an):
 q={}
 for h in an['channels']:
  target=h['target'];node=g.doc['nodes'][target['node']]['name'];s=an['samplers'][h['sampler']]
  t=g.values(s['input']);v=g.values(s['output']);how=s.get('interpolation','LINEAR')
  if target['path']=='weights':
   slots=g.sample(node,0)['morphs'];vals=np.asarray(v).reshape(len(t),len(slots))
   for i,name in enumerate(slots):q[node,'weights',name]=(t,vals[:,i].tolist(),how)
  else:q[node,target['path']]=(t,v,how)
 return q
ca={v['name']:v for v in a.doc['animations']};cb={v['name']:v for v in b.doc['animations']}
assert cb.keys()-ca.keys()=={'Calm gaze','Calm closed-lip smile'}
for name in ca:
 old,new=semantic(a,ca[name]),semantic(b,cb[name]);assert all(new[k]==v for k,v in old.items()),name
 for k in new.keys()-old.keys():
  assert k[-1]=='CalmGaze' and all(x==0 for x in new[k][1]),(name,k)
for name in list(cb.keys()-ca.keys()):
 q=semantic(b,cb[name]);active=[k for k,v in q.items()if k[-1]=='CalmGaze']
 assert len(active)==19 and all(q[k][1]==[0,0,1,1,0] for k in active)
print(json.dumps({'oldSHA':hashlib.sha256(a.raw).hexdigest(),'newSHA':hashlib.sha256(b.raw).hexdigest(),'baseMeshCount':len(N),'oldMorphDeltas':'all exact','oldClips':len(ca),'newCalmTargets':sorted(changed),'newClips':sorted(cb.keys()-ca.keys())},indent=2))
