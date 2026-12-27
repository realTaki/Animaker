"""Compare actual physical front locks in the same anatomical coordinates.
Retained root/layer overlap is not silently waived, and this is not a
whole-hairstyle separation proof. Report full pair tests, plus a visible
frontal region with any triangle crossing its boundary. Exact strict
triangle pairs use the shared noncoplanar geometric predicate."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('out',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from strict_crossing_gate import exact
parts=['principal sweep','central thin blade','splayed far fringe']
pairs=[('principal sweep','central thin blade'),('slim returning fork','splayed far fringe'),('splayed far fringe','last right narrow wisp')]
root_pairs=[('splayed far fringe','inner crown overlap 2')]
def read(p):return json.loads(p.read_text())
A,B=read(a.before),read(a.after)
assert A['names']==B['names'] and A['F']==B['F']
changed=[n for n,v,w in zip(A['names'],A['P'],B['P']) if v!=w]
assert set(changed)<=set(parts)
def report(d):
 full={};selfs={}
 for n in parts:
  i=d['names'].index(n);v=np.array(d['P'][i]);f=np.array(d['F'][i],int)
  selfs[n]=len(exact(v,f,np.ones(len(f),bool)))
 for n,m in pairs+root_pairs:
  i,j=[d['names'].index(x) for x in [n,m]]
  v,w=np.array(d['P'][i]),np.array(d['P'][j]);f,g=np.array(d['F'][i],int),np.array(d['F'][j],int)
  V=np.concatenate([v,w]);F=np.concatenate([f,g+len(v)])
  q=exact(V,F,np.arange(len(F))<len(f));q=q[(q[:,0]<len(f))&(q[:,1]>=len(f))]
  full[n+' / '+m]=len(q)
 V=[];F=[];owner=[];off=0
 for n,v,f in zip(d['names'],d['P'],d['F']):
  v=np.array(v);f=np.array(f,int);t=v[f]
  q=(t[:,:,1].max(1)>.35)&(t[:,:,1].min(1)<.65)&(t[:,:,2].max(1)>.32)&(abs(t[:,:,0]).min(1)<.32)
  if not q.any():continue
  V.append(v);F.append(f[q]+off);off+=len(v);owner.extend([n]*int(sum(q)))
 V=np.concatenate(V);F=np.concatenate(F);owner=np.array(owner)
 q=exact(V,F,np.isin(owner,parts));q=q[owner[q[:,0]]!=owner[q[:,1]]]
 c=Counter(' / '.join(sorted((owner[i],owner[j]))) for i,j in q)
 return {'full_pair_counts':{n+' / '+m:full[n+' / '+m] for n,m in pairs},'full_inner_underlayer_contact_counts':{n+' / '+m:full[n+' / '+m] for n,m in root_pairs},'own_internal_strict':selfs,'visible_region_strict':len(q),'visible_pairs':dict(c)}
r={'actual_changed_parts':changed,'before':report(A),'after':report(B),'scope':'No coplanar/tangent or swept pose checks. Visible anterior ROI y .35..65H, z>.32H and |x|<.32H; full pairs separately.'}
a.out.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if a.check:
 assert not any(r['after']['own_internal_strict'].values())
 assert all(v<=r['before']['full_pair_counts'][k] for k,v in r['after']['full_pair_counts'].items()),'A designated full strand/strand pair count increased'
 assert r['after']['visible_region_strict']<r['before']['visible_region_strict']
