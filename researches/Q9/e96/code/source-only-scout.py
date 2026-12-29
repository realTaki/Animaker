"""Actual neutral-only source foot geometry, no original target shape Vertices."""
from pathlib import Path
import sys,json
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,'ANIMAKE_LOCAL_PATHS/e96/p005')
from native_body import *
g=load(raw(),target=False);assert not g['truth'];P=g['P'];F=g['T']
loc=(P[:,0]>0)&(P[:,1]<.122);sel=loc[F].any(1)&(P[F,0].min(1)>0)
# Actual fixed source neutral positive foot face domain only, not target semantics.
T=F[sel];assert len(T)>1000
CENTER=(.066,.070,.043);SPAN=.232;N=768
out=[]
for y,p in [(90,0),(0,90),(0,-90),(45,35),(0,0)]:
 C=Camera(CENTER,SPAN,y,p,(N,N));h,_,d=raster(C(P),T,C.size,one_sided=False)
 z=clay(P,T,h,C);fn=f'actual-neutral-{y}-{p}.png';Image.fromarray(z).save(fn)
 print('source neutral projection',y,p,hf(fn),int((h>=0).sum()))
 mask=h>=0
 for zz in [-.045,-.025,0,.025,.05,.075,.095,.115,.13]:
  x=int(round(N/2+(-zz+CENTER[2])*N/SPAN-.5)) if y==90 and p==0 else None
  if p==90:
   ii=int(round(N/2+(zz-CENTER[2])*N/SPAN-.5));q=np.flatnonzero(mask[ii])
  elif y==90 and p==0:q=np.flatnonzero(mask[:,x])
  else:continue
  if len(q)==0:continue
  split=np.split(q,np.flatnonzero(np.diff(q)>1)+1);print('z',zz,'runs',list(map(len,split)), 'range',int(q[0]),int(q[-1]))
 out.append(Image.fromarray(z).resize((410,410)))
board=Image.new('RGB',(1230,820),'white')
for i,z in enumerate(out):board.paste(z,((i%3)*410,(i//3)*410))
board.save('actual-neutral-source-scout.jpg',quality=92)
r={'scope':'Actual native source neutral-only fixed positive foot isolated face owner original selection, no original target Vertices accessed. No candidate.', 'sourceArchiveSHA':hf(S/'private/Akane_1.1_patch.zip'),'sourceFBXSHA':sha(raw()),'originalNativeAttrs':attrs(g),'localNativeV':int(loc.sum()),'localSourceIncidentT':int(sel.sum()),'localActualNeutralRangeM':[P[loc].min(0).tolist(),P[loc].max(0).tolist()],'sourceAuthoredTargetMetaOnly':{x:g['meta'][x]for x in ('Foot_Slim','Toe_Slim','Heels','Highheels')},'board':hf('actual-neutral-source-scout.jpg')}
wr('scout.json',r);print('actual neutral qualification scout',hf('scout.json'),r['localNativeV'],r['localSourceIncidentT'])
