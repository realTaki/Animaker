"""Exact binary readback of every audited physical hair/garment/head array.
Role assets have identity parent transforms; named scarf node may use local
translation/scaling. Fail rather than assume unsupported rotation/parents."""
import argparse,json,re,sys
from pathlib import Path
from collections import Counter
import numpy as np
p=argparse.ArgumentParser();p.add_argument('asset',type=Path);p.add_argument('audit',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'));from topology_gate import GLB
g=GLB(str(a.asset));d=a.audit;hair=json.loads((d/'mesh-audit-input.json').read_text());head=json.loads((d/'head-geometry.json').read_text());G=json.loads((d/'garment-geometry.json').read_text()) if (d/'garment-geometry.json').exists() else []
nodes=g.doc['nodes'];N=[n for n in nodes if 'mesh' in n];parents={c:i for i,n in enumerate(nodes) for c in n.get('children',[])}
def identity(n):
 return n.get('translation',[0,0,0])==[0,0,0] and n.get('scale',[1,1,1])==[1,1,1] and n.get('rotation',[0,0,0,1])==[0,0,0,1] and 'matrix' not in n
def get(k):
 n=next(x for x in N if x['name']==k);idx=nodes.index(n);j=parents.get(idx)
 while j is not None:
  assert identity(nodes[j]),('unexpected nonidentity ancestor',k,j);j=parents.get(j)
 r=g.sample(k,0);assert n.get('rotation',[0,0,0,1])==[0,0,0,1] and 'matrix' not in n,k
 P=np.array(r['pos'],float)*np.array(n.get('scale',[1,1,1]))+np.array(n.get('translation',[0,0,0]));return P.astype('f4'),np.array(r['idx'],int).reshape(-1,3)
def same(k,P,F):
 v,f=get(k);assert np.array_equal(v,np.array(P,'f4')),k;assert np.array_equal(f,np.array(F,int)),k
for i,name in enumerate(hair['names']):
 k='hair_'+str(i).zfill(2)+'_'+re.sub('[^A-Za-z0-9_]','_',name);same(k,hair['P'][i],hair['F'][i])
k=next(n['name'] for n in N if n['name'].endswith('_head') and n['name'].startswith('semantic_'));same(k,head['vertices'],head['faces'])
seen=Counter();matched=0
for n in N:
 name=n.get('extras',{}).get('semanticName')
 if name is None:continue
 i=seen[name];seen[name]+=1
 part=next((q for q in G if q['name']==name+'#'+str(i)),None)
 if part:same(n['name'],part['P'],part['F']);matched+=1
assert matched==len(G),('garment count',matched,len(G))
out={'asset':a.asset.name,'physical_hair_exact':len(hair['names']),'head_exact_triangle_count':len(head['faces']),'garment_exact_mesh_count':len(G)}
a.out.write_text(json.dumps(out,indent=2));print(json.dumps(out))
