"""Actual source-visible local pink underlayer correction: V2 side pink
sheet exposed too wide in stock and posterior center underlying garment
shows through. Only four named independent pink guides change, all outer
dark P/I and seams unchanged. No fitted hidden depth claim."""
import json
from pathlib import Path
import numpy as np
D=Path(__file__).parent;d=json.loads((D/'hair-guides-v2.json').read_text());changes=[]
for l in d['locks']:
 name=l['name']
 if name not in ['pink.left-side','pink.right-side','pink.rear-inner-left','pink.rear-inner-right']:continue
 A=np.array(l['railLeft']);B=np.array(l['railRight']);C=(A+B)/2;old=np.r_[A,B].copy();t=np.array(l['stations'])
 y=C[:,1]
 if name.endswith('side'):
  # Actual front/profile pink only narrow triangular inner hem. Tuck the
  # middle region modestly inward/back; root/tip unchanged.
  w=np.exp(-((y-1.27)/.145)**4)*np.sin(np.pi*t)**.65
  dx=-np.sign(C[:,0])*.010*w;dz=-.018*w
  Cn=C+np.c_[dx,np.zeros(len(C)),dz];AA=A+(Cn-C);BB=B+(Cn-C)
 else:
  # Real rear source pink drape fills lower center between dark terminal
  # leaves; retain upper layer and actual terminal tip.
  w=np.exp(-((y-1.15)/.10)**4)*np.sin(np.pi*t)**.5
  Cn=C.copy();Cn[:,0]-=np.sign(C[:,0])*.009*w
  AA=Cn+(A-C)*(1+.11*w[:,None]);BB=Cn+(B-C)*(1+.11*w[:,None])
 # Exact original root and true terminal apex.
 AA[0]=A[0];BB[0]=B[0];AA[-1]=A[-1];BB[-1]=B[-1]
 l['railLeft']=AA.tolist();l['railRight']=BB.tolist();changes.append({'name':name,'maxMoveMm':float(np.max(np.linalg.norm(np.r_[AA,BB]-old,axis=1))*1000)})
d['actualLocalCorrection']=changes;(D/'hair-guides-v3.json').write_text(json.dumps(d,indent=2)+'\n');print(changes)
