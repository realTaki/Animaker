"""Actual R39 against R38f. Hair-local edits may move their own chains;
all nonhair mesh bytes, indices, face morph positions/normals and their
animation sampler values must stay exact.
"""
import sys,struct,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB,WIDTH,FORM
a,b=(GLB(v)for v in sys.argv[1:3])
def data(g,i):
 d=g.doc['accessors'][i];fmt='<'+str(WIDTH[d['type']])+FORM[d['componentType']]
 return b''.join(struct.pack(fmt,*r)for r in g.values(i))
def parts(g,n):
 node=g.node(n);p=g.doc['meshes'][node['mesh']]['primitives'][0]
 out={k:data(g,v)for k,v in p['attributes'].items()};out['indices']=data(g,p['indices'])
 for i,t in enumerate(p.get('targets',[])):
  for k,v in t.items():out[f'target{i}:{k}']=data(g,v)
 return out
def names(g):return {n['name']for n in g.doc['nodes']if 'mesh'in n}
assert names(a)==names(b)
changed=sorted(n for n in names(a)if parts(a,n)!=parts(b,n))
assert changed and all(re.match(r'^(Cream crown(?: sculpted fringe ink [0-5])?|Spring cowlick (?:solid|parting ink)|Front drape lock 1 (?:solid|parting ink|strand ink))$',n)for n in changed),changed
def clips(g):
 c={}
 for a in g.doc['animations']:
  q={}
  for h in a['channels']:
   j=h['target'];n=g.doc['nodes'][j['node']]['name'];s=a['samplers'][h['sampler']];key=(n,j['path'])
   q[key]=(data(g,s['input']),data(g,s['output']),s.get('interpolation','LINEAR'))
  c[a['name']]=q
 return c
old,new=clips(a),clips(b);assert old.keys()==new.keys()
ch=[]
for label in old:
 assert old[label].keys()==new[label].keys()
 for key in old[label]:
  if old[label][key]!=new[label][key]:
   assert key[1]!='weights',('Old face expression clip changed',label,key)
   # The separate short near-side lock changes its own armature/motion.
   ch.append((label,*key))
assert all('hair' in k[1].lower() or 'drape' in k[1].lower() for k in ch),ch
print(len(names(a))-len(changed),'actual shared meshes byte-exact; changed physical/ink parts:',changed)
print('All 10 prior clip names/channels and facial morph tracks preserved; changed hair-only sampled channels',len(ch),ch[:10])
