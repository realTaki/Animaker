"""Actual role optical style checkpoint: all physical parts other than
the explicitly authored ten eye meshes and all clip values stay exact."""
from pathlib import Path
import sys,re,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB
a,b=(GLB(p)for p in sys.argv[1:3])
def parts(g,n):
 s=g.node(n);p=g.doc['meshes'][s['mesh']]['primitives'][0]
 q={k:g.values(v)for k,v in p['attributes'].items()};q['indices']=g.values(p['indices'])
 for i,t in enumerate(p.get('targets',[])):
  for k,v in t.items():q[f't{i}:{k}']=g.values(v)
 return q,g.doc['materials'][p['material']]
A={n['name']for n in a.doc['nodes']if 'mesh'in n};B={n['name']for n in b.doc['nodes']if 'mesh'in n};assert A==B
changed={}
for n in sorted(A):
 x,m=parts(a,n);y,t=parts(b,n);assert x.keys()==y.keys()
 keys={k for k in x if x[k]!=y[k]}
 if keys or m!=t:
  z=re.fullmatch(r'(Iris blue|Iris dark limbus|Lower iris blush|Physical eyelid ink|Pupil) (-1|1)',n);assert z,n
  allowed={'Iris blue':{'POSITION','NORMAL','COLOR_0'},'Iris dark limbus':{'POSITION','NORMAL'},'Lower iris blush':{'POSITION','NORMAL'},'Physical eyelid ink':{'POSITION','NORMAL','t0:POSITION','t0:NORMAL'},'Pupil':set()}[z[1]]
  assert keys==allowed,(n,keys)
  assert (m!=t)==(z[1]in ('Iris dark limbus','Lower iris blush','Pupil')),n
  changed[n]=sorted(keys)
assert len(changed)==10
def clips(g):
 q={}
 for an in g.doc['animations']:
  for h in an['channels']:
   v=h['target'];n=g.doc['nodes'][v['node']]['name'];s=an['samplers'][h['sampler']]
   q[an['name'],n,v['path']]=(g.values(s['input']),g.values(s['output']),s.get('interpolation','LINEAR'))
 return q
assert clips(a)==clips(b)
print(json.dumps({'oldSHA':hashlib.sha256(a.raw).hexdigest(),'newSHA':hashlib.sha256(b.raw).hexdigest(),'unchangedMeshes':len(A)-10,'changedOptics':changed,'exactAnimationChannels':len(clips(a))},indent=2))
