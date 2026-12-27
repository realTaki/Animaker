"""Adjust actual front lock tails toward the observed inward-fanning curls.
Anatomical X/Y endpoints come from front frame 0; original 3D depth and
root shape are retained, all edits regenerate physical sweep and retest.
"""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();D=json.loads(a.source.read_text())
ends={
 'left long lock':([-.22,-.35,.32],[-.060,-.090,-.007]),
 'left inward curl':([-.19,-.32,.32],[-.048,-.073,-.006]),
 'right long lock':([.17,-.41,.34],[.065,-.081,-.008]),
 'right stray':([.25,-.37,.28],[.046,-.059,-.012])
}
for q in D['ribbons']:
 n=q['name'];v=np.array(q['rows']);C=v.mean(1);R=v-C[:,None];t=np.linspace(0,1,len(v))
 if n in ends:
  E,K=map(np.array,ends[n]);j=int(.48*(len(t)-1));A=C[j].copy();B=A+(C[j]-C[j-1])*2.;K=E+K
  for k in range(j+1,len(C)):
   u=(k-j)/(len(C)-1-j);C[k]=(1-u)**3*A+3*(1-u)**2*u*B+3*(1-u)*u*u*K+u**3*E
 elif n=='principal sweep':
  g=np.clip((t-.55)/.45,0,1)**2;C[:,0]+=.036*g;R*=1-.10*g[:,None,None]
 else:continue
 v=C[:,None]+R
 if n=='left long lock':
  # Exact root-side calibration from observed strict triangle contacts at
  # t=.009-.019 after refitting the lower center. Preserve nearby hair root.
  f=np.maximum(0,1-t/.24)**2;v+=f[:,None,None]*np.array([-.012,0,.005])
 q['rows']=np.round(v,6).tolist()
D['source']+='; approximate front frame 0 controlled inward curls; original depth and upper attachments retained; left first root clearance'
a.out.write_text(json.dumps(D,separators=(',',':')))
