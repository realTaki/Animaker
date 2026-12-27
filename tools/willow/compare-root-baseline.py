"""R40 compares actual root-only changes, not just topology counts."""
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
changed=[]
for n in sorted(names(a)):
 p,q=parts(a,n),parts(b,n);assert p.keys()==q.keys()
 keys={k for k in p if p[k]!=q[k]}
 if not keys:continue
 assert re.fullmatch(r'(Back curling curtain [06]|Long side curl 1) (solid|parting ink|strand ink)',n),n
 assert keys<={'POSITION','NORMAL'} and 'POSITION'in keys,(n,keys)
 changed.append(n)
 if n.endswith(' solid'):
  x,y=a.sample(n,0),b.sample(n,0);uv=a.values(x['attrs']['TEXCOORD_0'])
  stop=.16 if n.startswith('Back') else .25
  moved=[i for i,(v,w)in enumerate(zip(x['pos'],y['pos']))if v!=w]
  assert moved and max(uv[i][1]for i in moved)<stop,(n,max(uv[i][1]for i in moved))
  print(n,len(moved),'changed root vertices, max longitudinal UV',max(uv[i][1]for i in moved))
assert len(changed)==7,changed
def clips(g):
 c={}
 for an in g.doc['animations']:
  for h in an['channels']:
   j=h['target'];n=g.doc['nodes'][j['node']]['name'];s=an['samplers'][h['sampler']]
   c[an['name'],n,j['path']]=(data(g,s['input']),data(g,s['output']),s.get('interpolation','LINEAR'))
 return c
assert clips(a)==clips(b)
print(len(names(a))-len(changed),'actual mesh attributes exact; all unchanged skin/morph/indices and all',len(clips(a)),'animation tracks, seven root-only meshes changed')
