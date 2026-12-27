"""Measured role-specific lower rear lock guides, with preserved 3D depth.
The backside video is a separate approximate source view, not a solved
multiview projection. Image observations constrain X/Y and authored 3D
side profile supplies depth; this is a physical candidate, not a view warp.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
D=json.loads(a.source.read_text())
# Lower rose blade centre/width in the 3x crop of the raw rear frame 138.
# Coordinates are observed drawing controls. x/y projected into role H;
# existing 3D depth retained, so the actual reference side is not discarded.
# Width is a physical target in units H, not a pixel-following billboard.
pink={
 'rose outer curved right':([(278,250,.10),(255,335,.135),(223,381,.125),(169,415,.075),(115,428,.001)],.47),
 'rose lining clump 10':([(283,255,.085),(268,340,.11),(253,419,.075),(260,467,.045),(273,500,.001)],.50),
 'rose inner hooked right':([(329,135,.08),(322,256,.13),(315,372,.145),(324,446,.11),(358,518,.001)],.37),
 'rose central fine return':([(359,275,.09),(365,363,.10),(382,441,.085),(396,478,.04),(406,505,.001)],.51),
 'rose middle inner left':([(380,330,.12),(426,407,.15),(457,474,.135),(489,515,.075),(526,535,.001)],.55),
 'inner rose curtain ribbon 6':([(615,285,.075),(607,366,.10),(585,438,.08),(565,481,.05),(548,506,.001)],.56),
 'rose middle tapered left':([(669,140,.115),(669,257,.16),(670,345,.16),(651,444,.12),(590,527,.001)],.39),
 'rose lining clump 11':([(725,260,.085),(744,340,.10),(741,420,.086),(727,469,.05),(713,501,.001)],.50),
 'rose outer hooked left':([(756,280,.105),(795,360,.13),(836,398,.11),(864,414,.075),(882,421,.001)],.48)}
dark={'rear mantle lock 2':(.83,.012,.005,-.008),'rear mantle lock 3':(.76,.029,-.015,.008),
 'rear mantle lock 4':(.76,-.105,-.020,-.015),'rear mantle lock 5':(.72,-.02,.025,.010),
 'rear mantle lock 6':(.75,-.040,-.006,.004),'rear mantle lock 7':(.8,-.018,.01,.005)}
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
def interp(arr,t):
 base=np.linspace(0,1,len(arr));return np.stack([PchipInterpolator(base,arr[:,i])(t) for i in range(arr.shape[1])],-1)
for q in D['ribbons']:
 v=np.array(q['rows'],float);C=v.mean(1);R=v-C[:,None,:];t=np.linspace(0,1,len(v));name=q['name']
 if name in pink:
  points,start=pink[name];T=np.linspace(0,1,24);NC=interp(C,T);NR=interp(R[:,1],T)
  # True 3D anchor for the start, then smoothly connect measured x/y
  # controls. World coordinates use observed scale 194 px/H and rear roll.
  s=np.array(points,float);s[:,0]=(363-(200+s[:,0]/3))/194;s[:,1]=(296-(340+s[:,1]/3))/194
  # Enter the visible source trace before reaching its first y, otherwise
  # the hidden joining segment can bend horizontally and double back.
  testT=np.linspace(0,start,101);testY=interp(C,testT)[:,1];valid=testT[testY>s[0,1]+.12]
  if len(valid):start=float(valid[-1])
  A=interp(C,np.array([start]))[0];initialW=float(np.linalg.norm(interp(R[:,1],np.array([start]))[0])*2)
  control=np.vstack(([A[0],A[1],initialW],s))
  # Reparameterize along measured arc-length; the hidden join may cross
  # the first exposed point, so start the fitting in anatomical y order.
  for i in range(1,len(control)):control[i,1]=min(control[i,1],control[i-1,1]-.019)
  d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(control[:,:2],axis=0),axis=1))];d/=d[-1]
  select=T>=start;u=(T[select]-start)/(1-start)
  P=np.stack([PchipInterpolator(d,control[:,i])(u) for i in range(3)],1)
  NC[select,:2]=P[:,:2];length=np.linalg.norm(NR[select],axis=1)
  NR[select]*=(np.maximum(P[:,2],.001)/(2*np.maximum(length,1e-9)))[:,None]
  # Slight back-facing reveal near the separated ends. Keep anatomical
  # depth from the side guide and do not advance the roots.
  NC[:,2]-=.028*smooth((T-.68)/.32)
  v=NC[:,None,:]+np.stack([-NR,NR],1)
 else:
  if name in dark:
   width,dx,dy,dz=dark[name];g=smooth((t-.42)/.53);C+=g[:,None]*np.array([dx,dy,dz]);R*=1-(1-width)*g[:,None,None]
  if name in ('rear crossing lock left','rear crossing lock right'):
   # Actual reference has a descending diagonal tip, not a horizontal
   # strip across the lower hem. Keep upper route and turn one gradual arc.
   j=int(.55*(len(t)-1));A=C[j].copy();B=A+(C[j]-C[j-1])*2.2
   E=np.array(([.108,-.94,-.56] if name.endswith('left') else [-.19,-.92,-.57]))
   K=E-np.array([np.sign(E[0])*.05,-.095,-.005])
   for k in range(j+1,len(C)):
    u=(k-j)/(len(C)-1-j);C[k]=(1-u)**3*A+3*(1-u)**2*u*B+3*(1-u)*u*u*K+u**3*E
   R*=1-.19*smooth((t-.50)/.50)[:,None,None]
  if name=='left temple underlock':
   g=np.exp(-((t-.68)/.20)**2);R*=1-.32*g[:,None,None];C[1:-1]=(C[:-2]+2*C[1:-1]+C[2:])/4
  v=C[:,None,:]+R
 q['rows']=np.round(v,6).tolist()
D['source']+='; observed backside frame 138 lower rear silhouette blade measurements and retained side-view depth'
a.out.write_text(json.dumps(D,separators=(',',':')))
