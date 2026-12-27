"""Fixed-role actual front lock contact gate, full scope and front quadrant.
No camera-dependent geometry or invisible-intersection exemption.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from strict_crossing_gate import exact
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args();base=a.before;out=a.after
A=json.loads((base/'mesh-audit-input.json').read_text())
B=json.loads((out/'mesh-audit-input.json').read_text())
H=json.loads((out/'head-geometry.json').read_text())
G=json.loads((out/'garment-geometry.json').read_text())
assert A['F']==B['F'] and A['names']==B['names']
assert (base/'head-geometry.json').read_bytes()==(out/'head-geometry.json').read_bytes()
assert (base/'garment-geometry.json').read_bytes()==(out/'garment-geometry.json').read_bytes()
ix=[i for i,(p,q) in enumerate(zip(A['P'],B['P'])) if p!=q]
print('changed',[(i,A['names'][i],sum(a!=b for a,b in zip(A['P'][i],B['P'][i]))) for i in ix],flush=True)
assert [A['names'][i] for i in ix]==['slim returning fork','splayed far fringe','last right narrow wisp']
for i in ix:
 va=np.asarray(A['P'][i]);vb=np.asarray(B['P'][i]);assert va.shape==vb.shape==(446,3) and np.array_equal(va[:12],vb[:12]) and np.array_equal(va[-2],vb[-2])
 if A['names'][i]!='last right narrow wisp':assert np.array_equal(va[-14:],vb[-14:])
 f=np.asarray(B['F'][i],int);tri=vb[f];assert np.all(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>2e-12)

def run(D):
 V=[];F=[];labels=[];local=[];of=0
 for i,(p,f) in enumerate(zip(D['P'],D['F'])):
  p=np.asarray(p);f=np.asarray(f,int);V.append(p);F.append(f+of);labels.extend([i]*len(f));local.extend(range(len(f)));of+=len(p)
 V.append(np.array(H['vertices']));ff=np.asarray(H['faces'],int);F.append(ff+of);labels.extend([-1]*len(ff));local.extend(range(len(ff)));of+=len(V[-1])
 for k,g in enumerate(G):
  v=np.asarray(g['P']);f=np.asarray(g['F'],int);V.append(v);F.append(f+of);labels.extend([-2-k]*len(f));local.extend(range(len(f)));of+=len(v)
 P=np.concatenate(V);Q=np.concatenate(F);L=np.asarray(labels);T=P[Q];new=np.isin(L,ix)
 R=exact(P,Q,new);own=R[(L[R[:,0]]==L[R[:,1]])]
 pairs=R[L[R[:,0]]!=L[R[:,1]]];name=lambda i:D['names'][i] if i>=0 else 'HEAD' if i==-1 else 'CLOTH:'+G[-2-i]['name']
 C=Counter(' / '.join(sorted([name(L[i]),name(L[j])])) for i,j in pairs)
 visible=(T[:,:,1].max(1)>.35)&(T[:,:,1].min(1)<.78)&(abs(T[:,:,0]).min(1)<.34)&(T[:,:,2].max(1)>.32)
 selected=pairs[visible[pairs[:,0]]&visible[pairs[:,1]]]
 X=Counter(' / '.join(sorted([name(L[i]),name(L[j])])) for i,j in selected)
 print('self',len(own),'visible region',len(selected),'head all',sum(v for k,v in C.items() if 'HEAD' in k),'cloth all',sum(v for k,v in C.items() if 'CLOTH:' in k),'visible head',sum(v for k,v in X.items() if 'HEAD' in k),flush=True)
 return dict(own=int(len(own)),full_cross=dict(C),visible_cross=dict(X),visible_total=int(len(selected)))
r={'changed':[A['names'][i] for i in ix],'before':run(A),'after':run(B),'scope':'actual three selected front fringe meshes, full strict intersections with all other physical strands/head/garment parts; visible front region y .35..+.78, abs(x)<.34, z>.32; root/layer contacts recorded; not a claim of all-hair separation'}
(out/'fringe-form-contact.json').write_text(json.dumps(r,indent=2))
for k in sorted(set(r['before']['full_cross'])|set(r['after']['full_cross'])):
 o=r['before']['full_cross'].get(k,0);n=r['after']['full_cross'].get(k,0);v=r['before']['visible_cross'].get(k,0);w=r['after']['visible_cross'].get(k,0)
 if o!=n or v!=w:print(k,'total',o,n,'visible',v,w)

if a.check:
 b,n=r['before'],r['after']
 assert n['own']==0
 assert not any(v for k,v in n['full_cross'].items() if 'HEAD' in k or 'CLOTH:' in k)
 assert sum(n['full_cross'].values())<sum(b['full_cross'].values())
 assert n['visible_total']<b['visible_total']
 assert n['full_cross'].get('principal sweep / slim returning fork',0)==0
