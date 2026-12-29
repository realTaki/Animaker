from pathlib import Path
import json,sys,numpy as np,hashlib
repo,source,wd=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
m=PosedGLB(source);assert hashlib.sha256(source.read_bytes()).hexdigest()=='4856b3e338cf88574ab98c35c82266bf6e4946ac28cec4c4214ba92da4c09be0'
bone={n['name']:i for i,n in enumerate(m.nodes)}
def unit(x):return x/np.linalg.norm(x)
def phase(A,B,axis):
 # Phase basis at the actual first sleeve boundary point; cuff cyclic start nearest its same directed physical phase.
 c=A.mean(0);v=A[0]-c;e=unit(v-axis*(v@axis));o=np.cross(axis,e)
 def angle(P):
  d=P-P.mean(0);return np.arctan2(d@o,d@e)
 a=angle(A);b=angle(B);un=np.unwrap(a);sign=1 if un[-1]>un[0]else -1
 aa=np.unwrap(sign*a);assert (np.diff(aa)>0).all()
 k=int(np.argmin(abs(np.arctan2(np.sin(b),np.cos(b)))));b0=np.roll(b,-k);bb=np.unwrap(sign*b0);bb-=round(bb[0]/(2*np.pi))*2*np.pi
 assert (np.diff(bb)>0).all()
 return k,aa,bb,sign
rest={p.name:p for p in m.parts()};W=m.world()
ph={}
for side in 'LR':
 w=W[bone['hand.'+side]][:3,3];el=W[bone['forearm.'+side]][:3,3];axis=unit(w-el)
 A=rest['blouse.sleeve.'+side+'/0'].points[-40:-20];B=rest['sleeve.cuff.'+side+'/0'].points[:18]
 k,aa,bb,sign=phase(A,B,axis);ph[side]={'cuffStartIndex':k,'sleevePhaseRad':aa.tolist(),'cuffPhaseRad':bb.tolist(),'orientationSign':sign}
poses=[(None,0),('Gentle wave and return',.5),('Step in place and return',.5),('Look right and return',.5),('Finger flex and return',.5),('Step in place and return',.25),('Step in place and return',.75),('Step in place and return',1.0)]
rows=[]
for clip,t in poses:
 M=m.world(moved=m._at_time(clip,t) if clip else {});ps={p.name:p for p in(m.parts(clip=clip,time=t)if clip else m.parts())};res={}
 for side in 'LR':
  w=M[bone['hand.'+side]][:3,3];el=M[bone['forearm.'+side]][:3,3];axis=unit(w-el);A=ps['blouse.sleeve.'+side+'/0'].points[-40:-20];B=ps['sleeve.cuff.'+side+'/0'].points[:18];dist=np.linalg.norm(A[:,None,:]-B[None,:,:],axis=2)
  # Opposite boundary nearest-angle-independent distances; report axial center gap and closest point-to-point, not signed contact proof.
  res[side]={'axialCenterGapMM':float((B.mean(0)-A.mean(0))@axis*1000),'nearestVertexDistanceMM':float(dist.min()*1000),'meanAtoNearestBMM':float(dist.min(1).mean()*1000),'AaxialSpanMM':float(np.ptp(A@axis)*1000),'BaxialSpanMM':float(np.ptp(B@axis)*1000)}
 rows.append({'clip':clip,'time':t,'sides':res})
r={'sourceSHA':hashlib.sha256(source.read_bytes()).hexdigest(),'scope':'C native exact open sleeve distal and cuff proximal actual ring readback. No new candidate. Directed phase monotone; rest-defined cuff phase fixed for later native poses. Axial center gap and nearest vertices not proof of all surface gaps.','restPhase':ph,'priorActualGaps':rows}
(wd/'preflight-retained.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'phase':{k:v['cuffStartIndex']for k,v in ph.items()},'rows':rows},indent=2))
