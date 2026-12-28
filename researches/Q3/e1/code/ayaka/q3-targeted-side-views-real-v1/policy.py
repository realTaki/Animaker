"""Past-only side visibility policy, no source model/held observations."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
D=Path(__file__).parent;PREV=D.parent/'q3-visible-marker-selection-real-v1'
# Known camera pairs only; no prior held result/point access.
PAST={(y,0)for y in range(0,360,45)}|{(135,-30),(225,-30),(315,30),(45,30),(22,19),(112,-23),(202,17),(292,-21),(22,0),(112,0),(202,0),(292,0),(67,30),(157,-30),(247,30),(337,-30),(5,-18),(95,24),(185,-22),(275,20)}
HELD=[(35,15),(125,-12),(215,16),(305,-24)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def direction(y,p):
 a,b=np.deg2rad([y,p]);return np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
def angle(a,b):return float(np.degrees(np.arccos(np.clip(np.dot(a,b),-1,1))))
def choose(base):
 obs=base['views'];D0=[np.array(v['camera'][2])for v in obs];chosen=[];rows=[]
 for side in ['C2','C3']:
  tags=[m for m in base['markers']if m.startswith(side)]
  S=np.zeros(3);weights=[]
  for tag in tags:
   ids=[i for i,v in enumerate(obs)if tag in v['marks']];n=len(ids);w=3 if n==2 else (1 if n==1 else 0)
   for i in ids:S+=D0[i]*w
   weights.append({'marker':tag,'observedViews':ids,'weight':w})
  if np.linalg.norm(S)<1e-12:raise ValueError('No observed directional support for '+side)
  target=S/np.linalg.norm(S);cand=[]
  for y in range(0,360,15):
   for p in [-30,-15,0,15,30]:
    ang=(y,p);d=direction(*ang)
    if ang in PAST or ang in HELD or any(angle(d,q)<12 for q in D0+[direction(*a)for a in chosen]):continue
    cand.append({'angle':[y,p],'score':float(d@target)})
  cand.sort(key=lambda q:(-q['score'],q['angle'][0],q['angle'][1]));assert cand
  best=cand[0]['angle'];chosen.append(tuple(best));rows.append({'side':side,'weights':weights,'meanObservedDirection':target.tolist(),'chosen':best,'candidateScores':cand})
 generic=[(44,0),(224,0)]
 assert all(a not in PAST and a not in chosen and a not in HELD for a in generic)
 assert len(set(chosen+generic))==4 and not set(HELD)&PAST
 return {'targeted':rows,'T':[list(a)for a in chosen],'G':[list(a)for a in generic],'scope':'past acquired eight B marker observation lists only; no source XYZ/held data or unseen candidate camera visibility'}
if __name__=='__main__':
 p=PREV/'train/B-observations.json';q=json.loads(p.read_text());assert len(q['views'])==8
 data=choose(q);data['baseObservationSHA256']=sha(p)
 data['baseCandidateSHA256']=sha(PREV/'candidate/B.json');data['baseJointFreezeSHA256']=sha(PREV/'candidate-freeze.json')
 (D/'train/extra-view-decisions.json').write_text(json.dumps(data,indent=1));print('T',data['T'],'G',data['G'])
