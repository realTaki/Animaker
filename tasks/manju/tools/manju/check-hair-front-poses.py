"""Actual exported facial POSITION morphs against the same physical hair.
Scope matches the existing role critical anterior facial region. No skin or
dynamics pose is inferred: the ordinary static model has these four actual
morph targets, plus its neutral mesh."""
import argparse,json,sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('asset',type=Path);p.add_argument('audit',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[4];sys.path.insert(0,str(root/'base/qa'));from strict_crossing_gate import mesh,exact
D=json.loads(a.audit.read_text());V=[];F=[];labels=[];local=[];off=0
for i,(v,f) in enumerate(zip(D['P'],D['F'])):
 if i==0:continue
 v=np.array(v,float);f=np.array(f,int);t=v[f];q=(t[:,:,1].max(1)>.24)&(t[:,:,1].min(1)<.68)&(t[:,:,2].max(1)>.17)&(abs(t[:,:,0]).min(1)<.40)
 if q.any():V.append(v);F.append(f[q]+off);labels.extend([i]*int(q.sum()));local.extend(np.flatnonzero(q).tolist());off+=len(v)
out={}
for key,w in [('neutral',{}),('blinkHalf',{'blinkHalf':1}),('blinkNear',{'blinkNear':1}),('mouthSmall',{'mouthSmall':1}),('mouthWide',{'mouthWide':1}),('blinkMix',{'blinkHalf':.5,'blinkNear':.5}),('blinkPartial',{'blinkHalf':.5}),('mouthMix',{'mouthSmall':.5,'mouthWide':.5}),('blinkMouth',{'blinkNear':.5,'mouthWide':.5})]:
 _,p,f,_=mesh(a.asset,'semantic_063_head',0,w);t=p[f];q=(t[:,:,1].max(1)>.24)&(t[:,:,1].min(1)<.68)&(t[:,:,2].max(1)>.15)
 A=np.concatenate(V+[p]);B=np.concatenate(F+[f[q]+off]);I=np.asarray(labels+[-1]*int(q.sum()));r=exact(A,B,I>=0);r=r[(I[r[:,0]]==-1)|(I[r[:,1]]==-1)]
 from collections import Counter
 c=Counter(D['names'][I[x] if I[x]>=0 else I[y]] for x,y in r)
 loc=local+np.flatnonzero(q).tolist();contacts=[]
 for x,y in r:
  if I[x]==-1:x,y=y,x
  part=I[x];j=loc[x];h=loc[y];vv=A[B[x]];tri=A[B[y]];n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);n=n/max(np.linalg.norm(n),1e-12)
  contacts.append({'name':D['names'][part],'hair_triangle':j,'head_triangle':h,'hair_vertices':D['F'][part][j],'center':vv.mean(0).tolist(),'head_normal':n.tolist()})
 out[key]={'weights':w,'strict_pairs':len(r),'anterior_head_triangles':int(q.sum()),'parts':dict(c),'contacts':contacts};
 print(key,len(r),dict(c),flush=True)
from pathlib import Path
a.out.write_text(json.dumps(out,indent=2));assert not any(x['strict_pairs'] for x in out.values())
