"""Known neutral only source shoulder/upper arm true profile support and W overlap."""
import sys,numpy as np,json
from PIL import Image,ImageDraw
sys.path.insert(0,'private-replay/hand-planar-fit')
from native_body import *
g=load(raw(),False);assert not g['truth'];P=g['P'];F=g['T'];W=g['nativeWeights']
# Original source positive shoulder region and intentionally separate source isolated observation domain.
loc=(P[:,0]>.035)&(P[:,0]<.185)&(P[:,1]>1.044)&(P[:,1]<1.177)
core=loc&(P[:,0]>=.085)&(P[:,0]<=.145)&(P[:,1]>=1.075)&(P[:,1]<=1.161)
obs=(P[:,0]>0)&(P[:,0]<.235)&(P[:,1]>1.04)&(P[:,1]<1.182)
sel=obs[F].any(1)&(P[F,0].min(1)>0)
v=np.stack(list(W.values()));r=(W['Shoulder_L']+W['UpperArm_L']+W['UpperArm_Twist_L']);tot=v.sum(0);owner=np.divide(r,tot,out=np.zeros_like(r),where=tot>0)
print('actual local/core native rows',loc.sum(),core.sum(),'incidentT',loc[F].any(1).sum(),core[F].any(1).sum(),'source isolated nativeT',sel.sum())
print('original native shoulder+upper arm owner field core min/mean/max',np.min(owner[core]),np.mean(owner[core]),np.max(owner[core]),'native local support group stats',np.percentile(owner[loc],[0,10,25,50,75,90,100]))
CENTER=(.115,1.115,.008);SPAN=.245;N=768;d=SPAN/N
for k in [(0,0),(0,90)]:
 C=Camera(CENTER,SPAN,*k,(N,N));h,_,dep=raster(C(P),F[sel],C.size,one_sided=False);m=h>=0;im=clay(P,F[sel],h,C);fn=f'actual-known-isolated-{k[1]}.png';Image.fromarray(im).save(fn)
 for x in [.075,.085,.095,.105,.115,.125,.135,.145,.155,.165]:
  i=int(round(N/2+(x-CENTER[0])/d-.5));q=np.flatnonzero(m[:,i]);rr=np.split(q,np.flatnonzero(np.diff(q)>1)+1)if len(q)else []
  print('actual source',k,'x',x,'ranges',[(len(z),int(z[0]),int(z[-1]))for z in rr])
