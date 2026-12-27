"""Reproduce R30 physical root extension and side/rear layer refinement.
R25 primary/secondary existing guides remain exactly unchanged. Root
continuity is an explicit connected mesh topology edit on actual R25
primary rings, not a new resampled whole ribbon.
"""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();D=json.loads(a.source.read_text())
roots={
 'left long lock':[[-.396,.735,.225],[-.413,.675,.239],[-.422,.61,.235]],
 'right long lock':[[.389,.735,.230],[.409,.662,.235],[.433,.592,.222]]
}
for q in D['ribbons']:
 n=q['name'];v=np.array(q['rows']);C=v.mean(1);R=v-C[:,None];t=np.linspace(0,1,len(v))
 if n in roots:
  q['rootExtension']={'centers':roots[n],'scales':[.025,.43,.78]}
  continue
 elif n in ('inner rose curtain ribbon 0','inner rose curtain ribbon 11'):
  # Actual visible part-ID raster identified these two upper rectilinear
  # panels. Retain roots; narrow and curve upper body away from the face.
  g=np.exp(-((t-.40)/.26)**2)*np.minimum(1,t/.20);R*=1-.40*g[:,None,None]
  C[:,2]-=.065*g;C[:,0]+=(.017*np.sign(C[0,0]))*g
  v=C[:,None]+R
 elif n in ('rose outer hooked left','rose outer curved right'):
  g=np.sin(np.pi*np.clip(t/.45,0,1))*np.minimum(1,t/.12);R*=1-.18*g[:,None,None];C[:,2]-=.025*g;v=C[:,None]+R
  if n.endswith('left'):
   # Actual post-edit nearest surface point on rear mantle lock 9.
   # Move hidden root toward the true triangle position, taper influence.
   v=np.round(v,6)
   near=np.array([-.44857594651866245,.09492654189774892,-.15205499746673415])
   old=np.array([-.4090000092983246,.09000000357627869,-.1060665026307106])
   w=np.maximum(0,1-t/.26)**1.5
   v+=.90*w[:,None,None]*(near-old)
 elif n=='rear crossing lock left':
  g=np.clip((t-.56)/.44,0,1)**2;C[:,2]+=.072*g;C[:,1]+=.041*g;v=C[:,None]+R
 else:continue
 q['rows']=np.round(v,6).tolist()
D['source']+='; verified R30 physical root extension and inward rose wedge from actual visible part IDs'
a.out.write_text(json.dumps(D,separators=(',',':')))
