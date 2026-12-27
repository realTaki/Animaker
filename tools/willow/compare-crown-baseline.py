"""Compare final decorated crown against the last accepted Willow role.

Inputs must be exact actual standard GLBs. The separate hair-layer and
pose reports still apply. This gate names the new mesh scope: it is not a
general all-body collision or likeness assertion.
"""
import sys, re, json, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB
from strict_crossing_gate import exact,cross_exact
a,b=(GLB(p)for p in sys.argv[1:3])
def names(g):return {n['name']for n in g.doc['nodes']if 'mesh'in n}
def binding(g,skin):
 a=g.doc['accessors'][skin['inverseBindMatrices']];assert a['type']=='MAT4' and a['componentType']==5126
 v=g.doc['bufferViews'][a['bufferView']];off=v.get('byteOffset',0)+a.get('byteOffset',0);stride=v.get('byteStride',64)
 return ([g.doc['nodes'][i]['name']for i in skin['joints']],tuple(bytes(g.bin[off+stride*i:off+stride*i+64])for i in range(a['count'])))
def part(g,n):
 node=g.node(n);p=g.doc['meshes'][node['mesh']]['primitives'][0]
 q={k:g.values(v)for k,v in p['attributes'].items()};q['indices']=g.values(p['indices'])
 for i,t in enumerate(p.get('targets',[])):
  for k,v in t.items():q[f't{i}:{k}']=g.values(v)
 joint=g.doc['skins'][node['skin']]
 return q,g.doc['materials'][p['material']],binding(g,joint)
A,B=names(a),names(b);new={'Cream crown sculpted fringe ink '+str(i)for i in [6,7]}|{'Cream crown physical glint '+str(i)for i in range(4)}
assert B-A==new and not A-B
scope={'Cream crown'}|{'Cream crown sculpted fringe ink '+str(i)for i in range(6)}
changes={}
for n in sorted(A):
 x,m,j=part(a,n);y,t,k=part(b,n);assert x.keys()==y.keys() and m==t and j==k,n
 ch={v for v in x if x[v]!=y[v]}
 if ch:assert n in scope and ch<={'POSITION','NORMAL','TEXCOORD_0'},(n,ch);changes[n]=sorted(ch)
 if n=='Cream crown':assert ch=={'POSITION','NORMAL'},ch
assert changes.keys()==scope
def clips(g):
 q={}
 for an in g.doc['animations']:
  for h in an['channels']:
   v=h['target'];n=g.doc['nodes'][v['node']]['name'];s=an['samplers'][h['sampler']]
   q[an['name'],n,v['path']]=(g.values(s['input']),g.values(s['output']),s.get('interpolation','LINEAR'))
 return q
assert clips(a)==clips(b)
def mesh(g,n):
 z=g.sample(n,0);return np.array(z['pos']),np.array(z['idx']).reshape(-1,3)
cap,cf=mesh(b,'Cream crown')
attached={}
for n in sorted((scope|new)-{'Cream crown'}):
 v,f=mesh(b,n)
 q,_,(joint_names,_)=part(b,n)
 assert all(sum(w)>0.999999 and all(joint_names[j]=='Head' for j,z in zip(js,w) if z>1e-6) for js,w in zip(q['JOINTS_0'],q['WEIGHTS_0'])),n
 crossing=len(cross_exact(v,f,cap,cf));selfcross=len(exact(v,f,np.ones(len(f),bool)))
 assert crossing==selfcross==0,(n,crossing,selfcross)
 attached[n]={'vertices':len(v),'triangles':len(f),'self':selfcross,'crown':crossing}
print(json.dumps({'oldSHA':hashlib.sha256(a.raw).hexdigest(),'newSHA':hashlib.sha256(b.raw).hexdigest(),'unchangedOldMeshes':len(A)-len(changes),'changedParts':changes,'newParts':sorted(new),'exactAnimationChannels':len(clips(a)),'crownDetails':attached},indent=2))
