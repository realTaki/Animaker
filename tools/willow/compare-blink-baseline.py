"""R37 must add real named deformation slots without changing R36b rest
geometry, existing Joy target values, or any existing animation semantics.
"""
import sys,struct
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB,WIDTH,FORM
a=GLB(sys.argv[1]);b=GLB(sys.argv[2])
def data(g,i):
 d=g.doc['accessors'][i];fmt='<'+str(WIDTH[d['type']])+FORM[d['componentType']]
 return b''.join(struct.pack(fmt,*r)for r in g.values(i))
def parts(g,name):
 n=g.node(name);m=g.doc['meshes'][n['mesh']];p=m['primitives'][0];base={k:data(g,v)for k,v in p['attributes'].items()};base['indices']=data(g,p['indices'])
 names=m.get('extras',{}).get('targetNames',[]);targets={n:{k:data(g,v)for k,v in t.items()}for n,t in zip(names,p.get('targets',[]))}
 return base,targets
names=lambda g:{n['name']for n in g.doc['nodes']if 'mesh'in n}
assert names(a)==names(b)
slot=sys.argv[3] if len(sys.argv)>3 else 'Blink'
expected=7 if slot=='Blink' else 4 if slot=='ClosedSmile' else None
assert expected is not None
new_slots=[]
for n in names(a):
 p,q=parts(a,n);r,s=parts(b,n);assert p==r,n
 assert set(q)<=set(s) and all(q[k]==s[k]for k in q),n
 if slot in s and slot not in q:new_slots.append(n)
assert len(new_slots)==expected
def animations(g):
 out={}
 for cl in g.doc['animations']:
  rows={}
  for ch in cl['channels']:
   t=ch['target'];n=g.doc['nodes'][t['node']];s=cl['samplers'][ch['sampler']];times=data(g,s['input']);interp=s.get('interpolation','LINEAR')
   if t['path']!='weights':rows[n['name'],t['path']]=(times,data(g,s['output']),interp);continue
   m=g.doc['meshes'][n['mesh']];keys=m['extras']['targetNames'];v=[x[0]for x in g.values(s['output'])];assert len(v)%len(keys)==0
   for j,k in enumerate(keys):rows[n['name'],'weights:'+k]=(times,b''.join(struct.pack('<f',z)for z in v[j::len(keys)]),interp)
  out[cl['name']]=rows
 return out
A=animations(a);B=animations(b)
assert set(B)-set(A)==({'Natural blink','Eyes closed smile'} if slot=='Blink' else {'Closed-lip smile','Closed-lip eye smile'})
for clip,channels in A.items():assert all(B[clip].get(key)==value for key,value in channels.items()),clip
print('Actual same asset: all',len(names(a)),'previous plate/index/UV/weights exact; previous named morph deltas and',len(A),'original clip semantics exact; new physical',slot,'slots',sorted(new_slots))
