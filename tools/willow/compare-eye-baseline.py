"""Verify R36 eye revision does not reopen or rebind the R35c mouth, hair,
wardrobe or animation. Reads actual portable attributes and morph deltas.
"""
from pathlib import Path
import sys,struct
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB,WIDTH,FORM
a=GLB(sys.argv[1]);b=GLB(sys.argv[2])
def values(g,i):
 d=g.doc['accessors'][i];w=WIDTH[d['type']];fmt='<'+str(w)+FORM[d['componentType']]
 return b''.join(struct.pack(fmt,*v) for v in g.values(i))
def attrs(g,name):
 node=g.node(name);p=g.doc['meshes'][node['mesh']]['primitives'][0]
 o={k:values(g,v) for k,v in p['attributes'].items()};o['indices']=values(g,p['indices'])
 for j,t in enumerate(p.get('targets',[])):
  for k,v in t.items():o['target'+str(j)+k]=values(g,v)
 return o
aa={n['name'] for n in a.doc['nodes'] if 'mesh' in n};bb={n['name'] for n in b.doc['nodes'] if 'mesh' in n}
changed=[n for n in sorted(aa&bb) if attrs(a,n)!=attrs(b,n)]
allowed=('White of eye','Iris','Pupil','Lower iris','Upper specular','Physical eyelid','Upper lid fold','Warm eyebrow','Tiny nose shade','Explicit low polygon head')
assert all(n.startswith(allowed) for n in changed),changed
removed=set(aa-bb);assert all(n.startswith(('Iris upper ink wash','Lower eye light','Swept outer eyeliner','Outer lash')) for n in removed)
assert not bb-aa and len(removed)==10
def animations(g):
 out={}
 for cl in g.doc['animations']:
  c={}
  for channel in cl['channels']:
   t=channel['target'];n=g.doc['nodes'][t['node']]['name'];s=cl['samplers'][channel['sampler']]
   c[n,t['path']]=(values(g,s['input']),values(g,s['output']),s.get('interpolation','LINEAR'))
  out[cl['name']]=c
 return out
assert animations(a)==animations(b)
print({'unchanged':len(aa&bb)-len(changed),'changed':changed,'removed':sorted(removed),'unchangedClips':list(animations(a))})
