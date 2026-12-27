"""Diagnostic strict crossings inside posterior head/hair neighborhood.
Roots necessarily overlap the underlying scalp; compare reports, not claim
that legitimate layered hair is a globally separated assembly."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('head',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'base/qa'));from strict_crossing_gate import exact
D=json.loads(a.input.read_text());H=json.loads(a.head.read_text());P=[];F=[];I=[];local=[];off=0
for v,f,name in zip(D['P'],D['F'],D['names']):
 if 'closed scalp' in name:continue
 v=np.array(v,float);f=np.array(f,int);q=v[f];m=(q[:,:,1].max(1)>-.12)&(q[:,:,1].min(1)<.43)&(q[:,:,2].min(1)<-.07)
 if m.any():P.append(v);F.append(f[m]+off);I.extend([name]*int(m.sum()));local.extend(np.flatnonzero(m).tolist());off+=len(v)
v=np.array(H['vertices'],float);f=np.array(H['faces'],int);q=v[f];m=(q[:,:,1].max(1)>-.12)&(q[:,:,1].min(1)<.43)&(q[:,:,2].min(1)<-.07);P.append(v);F.append(f[m]+off);I.extend(['HEAD']*int(m.sum()));local.extend(np.flatnonzero(m).tolist());I=np.array(I);F=np.concatenate(F);P=np.concatenate(P);q=exact(P,F,I!='HEAD');q=q[(I[q[:,0]]=='HEAD')|(I[q[:,1]]=='HEAD')]
c=Counter(I[x] if I[x]!='HEAD' else I[y] for x,y in q)
contacts=[]
for x,y in q:
 if I[x]=='HEAD':x,y=y,x
 contacts.append([str(I[x]),local[x],local[y]])
contacts.sort()
out={'strict_head_hair_posterior_pairs':len(q),'parts':dict(c),'contacts':contacts,'scope':'y−.12..+.43 and any triangle z<−.07, excludes scalp but not deliberately embedded hair roots; pair numbers diagnostic only'}
a.out.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='contacts'},indent=2))
