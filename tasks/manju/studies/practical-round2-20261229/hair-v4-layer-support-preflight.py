"""Actual Manju source rear excludes visible pink above raw y~400. Tuck only
source-observed upper side/exterior pink layers within actual retained dark
surface support; lower pink and all dark topology preserved. Actual source
front/side visible pink narrowed; no hidden source geometry."""
import json
from pathlib import Path
import numpy as np
from eye_contract import front_depth
D=Path(__file__).parent;d=json.loads((D/'hair-guides-v3.json').read_text());m=json.loads((D/'hair-mesh-v3.json').read_text())
P=[];I=[];off=0
for q in m['results']:
 if not q['category'].startswith('crown-rear'):continue
 p=np.array(q['mesh']['P']);f=np.array(q['mesh']['F']);P.append(p);I.append(f+off);off+=len(p)
P=np.concatenate(P);I=np.concatenate(I);T=P[I]
def rear_depth(xy):
 pp=P.copy();pp[:,2]*=-1;return -front_depth(pp,I,xy)
def width_at(y):
 pts=[]
 for i,j in [(0,1),(1,2),(2,0)]:
  a,b=T[:,i],T[:,j];q=(a[:,1]-y)*(b[:,1]-y)<0;pts+=list(a[q]+((y-a[q,1])/(b[q,1]-a[q,1]))[:,None]*(b[q]-a[q]))
 if not pts:return .12
 return float(max(abs(np.array(pts)[:,0])))
changes=[]
for l in d['locks']:
 n=l['name']
 if n not in ['pink.left-side','pink.right-side','pink.rear-left-exterior','pink.rear-right-exterior','pink.rear-inner-left','pink.rear-inner-right']:continue
 A=np.array(l['railLeft']);B=np.array(l['railRight']);C=(A+B)/2;old=np.r_[A,B].copy();t=np.array(l['stations']);y=C[:,1]
 if n.endswith('side') or n.endswith('exterior'):
  # Source rear upper region dark coverage until lower shoulder. Fade into
  # free distinct pink tips; keep planted root and terminal point.
  w=np.clip((y-1.18)/.12,0,1);w=w*w*(3-2*w);w*=np.sin(np.pi*t)**.55
  Cn=C.copy();Cn[:,0]-=np.sign(C[:,0])*.012*w
  A2=Cn+(A-C)*(1-.27*w[:,None]);B2=Cn+(B-C)*(1-.27*w[:,None])
  for a in [A2,B2]:
   for k,p in enumerate(a):
    if w[k]>.10:
     mx=width_at(p[1])-.006
     p[0]=(1-w[k])*p[0]+w[k]*np.clip(p[0],-mx,mx)
   z=rear_depth(a[:,:2]);q=np.isfinite(z)&(w>.10)
   a[q,2]+=w[q]*np.maximum(0,z[q]+.006-a[q,2])
 else:
  # Real posterior lower pink overlap covers the observed garment slit.
  w=np.exp(-((y-1.145)/.085)**4)*np.sin(np.pi*t)**.6
  Cn=C.copy();Cn[:,0]-=np.sign(C[:,0])*.008*w;Cn[:,2]-=.009*w
  A2=Cn+(A-C)*(1+.10*w[:,None]);B2=Cn+(B-C)*(1+.10*w[:,None])
 A2[0]=A[0];B2[0]=B[0];A2[-1]=A[-1];B2[-1]=B[-1]
 W=np.linalg.norm(B2-A2,axis=1);l['frontHeight']=np.minimum(np.asarray(l['frontHeight']),.20*W).tolist();l['backDepth']=np.minimum(np.asarray(l['backDepth']),.09*W).tolist()
 l['railLeft']=A2.tolist();l['railRight']=B2.tolist();changes.append(dict(name=n,maxMoveMm=float(np.max(np.linalg.norm(np.r_[A2,B2]-old,axis=1))*1000)))
d['actualRearSupportLocalChange']=changes;(D/'hair-guides-v4.json').write_text(json.dumps(d,indent=2)+'\n');print(changes)
