"""Role-local physical guide clearance from strict actual intersection pairs.
Moves guide centres in the true head triangle normal direction; never moves
or edits the camera. Radius and amount are explicit, and actual mesh must
be regenerated and independently retested. The generic sweep is unchanged.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
p=argparse.ArgumentParser();p.add_argument('guides',type=Path);p.add_argument('report',type=Path);p.add_argument('out',type=Path);p.add_argument('--step',type=float,default=.025);a=p.parse_args()
D=json.loads(a.guides.read_text());Q=defaultdict(list)
for r in json.loads(a.report.read_text())['face_contacts']:Q[r['name']].append(r)
for q in D['ribbons']:
 rows=np.array(q['rows']);n=len(rows);name=q['name'];K=Q.get(name,[])
 if not K:continue
 P=np.array([r['center'] for r in K]);N=np.array([r['normal'] for r in K]);C=rows.mean(1);dist=np.linalg.norm(C[:,None]-P[None,:],axis=2)
 # Smooth local influence along existing authored guide. Strongest
 # contribution is capped; many intersections cannot exaggerate movement.
 W=np.exp(-(dist/.095)**2);rootFade=np.clip(np.linspace(0,1,n)/.16,0,1)**2
 amp=np.max(W,axis=1)*rootFade;direc=W@N;direc/=np.maximum(1e-8,np.linalg.norm(direc,axis=1,keepdims=True))
 adjustment=a.step*amp[:,None]*direc
 q['rows']=np.round(rows+adjustment[:,None,:],6).tolist()
 print(name,len(K),'maximum local shift',round(float(np.linalg.norm(adjustment,axis=1).max()),5))
D['source']+='; actual strict head-intersection normal clearance step'
a.out.write_text(json.dumps(D,separators=(',',':')))
