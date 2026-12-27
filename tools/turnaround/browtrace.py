"""Measure an unoccluded neutral eyebrow. The optional output is a handful of
cubic centreline/radius ratios, NOT paint pixels or prescribed reference yaw."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image
from bare import bare,comp,xyextent
from report import panel,ANGLES

def trace(im,points,eye):
 if eye+'Iris' not in points:return None
 a=np.asarray(im.convert('RGB')).astype(float);yy,xx=np.indices(a.shape[:2]);h=points['chin'][1]-points['crown'][1];x,y=points[eye+'Iris']
 mask=(a.max(2)<147)&(abs(xx-x)<.185*h)&(yy>y-.17*h)&(yy<y-.042*h)
 cand=[]
 for seg in comp(mask,5):
  l,u,r,d=xyextent(seg);w=r-l+1;hh=d-u+1;delta=(y-np.mean(np.where(seg)[0]))/h
  if .065<w/h<.31 and w/hh>2.3 and .077<delta<.153:
   cost=abs(delta-.104)+.25*abs((l+r)*.5-x)/h-.1*w/h;cand.append((cost,seg))
 if not cand:return None
 seg=min(cand,key=lambda s:s[0])[1];l,_,r,_=xyextent(seg);span=r-l
 Y=[];R=[];T=[]
 for x1 in range(l,r+1):
  v=np.where(seg[:,x1])[0]
  if len(v)==0:continue
  t=(x1-l)/span;t=t if eye=='near' else 1-t;T.append(t);Y.append(v.mean()/span);R.append((v.max()-v.min()+1)*.5/span)
 t=np.array(T);m=np.stack([(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3],1)
 # A pin or single antialiased line cannot generate a thick extension off of a real corner.
 cy=np.linalg.lstsq(m,np.array(Y),rcond=None)[0];rad=np.clip(np.linalg.lstsq(m,np.array(R),rcond=None)[0],.0015,.095)
 return {'y':np.round(cy-np.dot(cy,[.125,.375,.375,.125]),4).tolist(),'radius':np.round(rad,4).tolist(),'pixels':int(seg.sum())}
if __name__=='__main__':
 im=Image.open(sys.argv[1]);out={}
 for k in (0,30,45,56,60,90):
  a=panel(im,k);p,_=bare(a);out[str(k)]={name:t for name in ('near','far') if (t:=trace(a,p,name))}
 Path(sys.argv[2]).write_text(json.dumps(out,separators=(',',':'))+'\n')
