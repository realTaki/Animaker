"""Role-specific 3D edits after comparing actual source hair and haircut 10.
Moves existing major locks rather than adding random teeth. The measured
root contact diagnostic is input, not source media. Output is editable 3D data.
"""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('guides',type=Path);p.add_argument('contact',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
D=json.loads(a.guides.read_text());Q=json.loads(a.contact.read_text());contacts={r['name']:r for r in Q['separated_candidates']}
# width scale at lower part, tip dx, raise dy, rear tip dz, all in head H.
rear={'rear mantle lock 2':(.83,.015,.040,-.008),'rear mantle lock 3':(.73,.044,.112,-.005),
 'rear mantle lock 4':(.68,.010,.025,-.014),'rear mantle lock 5':(.76,-.048,.095,-.006),
 'rear mantle lock 6':(.73,-.046,.102,-.007),'rear mantle lock 7':(.84,-.034,.050,.005),
 'rear crossing lock left':(.67,.062,.120,-.012),'rear crossing lock right':(.73,-.050,.070,-.006)}
front={'principal sweep':(.75,-.015,.035,.005),'central thin blade':(.76,.013,.021,.004),
 'slim returning fork':(.78,.022,.019,.005),'splayed far fringe':(.81,.008,.023,.006),
 'last right narrow wisp':(.87,.009,.015,.003),
 'left long lock':(.79,-.035,.015,.008),'left inward curl':(.74,.020,.004,.010),
 'right long lock':(.82,.026,.018,.012),'right stray':(.86,.022,.015,.004)}
for q in D['ribbons']:
 v=np.asarray(q['rows'],float);n=len(v);t=np.linspace(0,1,n);C=v.mean(axis=1);R=v-C[:,None,:]
 name=q['name'];tune=rear.get(name,front.get(name))
 if tune:
  w,dx,dy,dz=tune
  # retain actual root width and smoothly reshape lower/directional
  # strands; tips can have different sweeps and lengths.
  f=np.clip((t-.30)/.70,0,1);g=f*f*(3-2*f);v=C[:,None,:]+R*(1-(1-w)*g[:,None,None])+g[:,None,None]*np.array([dx,dy,dz])
 if name.startswith('rose ') and 'lining clump' not in name:
  # Let true underlayer ends become visible in negative spaces of the
  # darker top layer, without advancing their roots or changing the scalp.
  g=np.clip((t-.58)/.42,0,1);v[:,:,2]-=(.015+.012*np.sin(len(name)))*g[:,None]**1.4
 if name.startswith('inner crown overlap') and float(v[-1,:,2].mean())>.14:
  # Trim hidden frontal underlayer ends above the face. The separately
  # measured outer forelocks determine the final silhouette.
  g=np.clip((t-.72)/.28,0,1);v[:,:,1]+=.038*g[:,None]**1.6
 if name in contacts:
  c=contacts[name];target=c['center_contact_point'];center=np.array(c['root_center'])
  if target is not None and c['center_contact_H']<.18:
   delta=np.asarray(target)-center;g=np.maximum(0,1-t/.28)**1.6
   v+=delta[None,None,:]*.93*g[:,None,None]
 # Three hidden crown strips acquired a short upward U-turn at the old
 # irregular hem, and one inner rose clump has a sub-resolution return.
 # A physically simple tapered tail here is preferable to a folded
 # hidden layer. Preserve the large visible outer curls unchanged.
 if name in ['inner crown overlap 1','inner crown overlap 5','inner crown overlap 13']:
  v=v[:11].copy();C=v.mean(1);R=v-C[:,None,:]
  R[-3]*=.84;R[-2]*=.52;R[-1]*=.004
  C[-1]=C[-2]+.70*(C[-1]-C[-2]);v=C[:,None,:]+R
 if name=='rose lining clump 11':
  v=v[:-1].copy();C=v.mean(1);R=v-C[:,None,:];R[-2]*=.61;R[-1]*=.016;C[-1]=C[-2]+.77*(C[-1]-C[-2]);v=C[:,None,:]+R
 q['rows']=np.round(v,6).tolist()
D['source']+='; reviewed 10-to-11 controlled 3D tip/width/attachment revisions'
a.out.write_text(json.dumps(D,separators=(',',':')))
