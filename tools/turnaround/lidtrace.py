"""Measure visible *ink*, separately from the bright-pigment mask of an eye.
Traces are eight points on each edge. Posterior/far occlusions are marked missing
if no plausible thin, near-neutral dark line survives. Carries no image assets."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.ndimage import median_filter
from PIL import Image
from report import crop,field,panel,load
TS=np.array([-.14,0.,.20,.4,.6,.8,1.,1.14])
def trace(a,p,eye):
 f=field(p);l=f(p[eye+'ApertureL']);r=f(p[eye+'ApertureR']);u=f(p[eye+'ApertureTop']);color=a.astype(int)
 h=np.ptp([u[1],f(p[eye+'ApertureLow'])[1]]);w=r[0]-l[0]
 if w<10:return
 x0,x1=(l[0],r[0]) if eye=='near' else (r[0],l[0])
 xs=np.linspace(x0-.14*(x1-x0),x0+1.14*(x1-x0),max(20,round(w*1.3)))
 span=np.clip((xs-x0)/(x1-x0),0,1)
 prior=u[1]-h*.13+h*.23*(np.maximum(.32-span,0)/.32)**1.6+h*.10*np.maximum(span-.73,0)/.27
 track=[]
 for j,x in enumerate(xs):
  col=color[:,np.clip(round(x),0,a.shape[1]-1)];R,G,B=col.T
  mask=(R<76)&(G<67)&(B<81)&((B-R)<17)&((B-G)<25)
  yy=np.where(mask&(np.arange(len(R))>=prior[j]-h*.44)&(np.arange(len(R))<=prior[j]+h*.42))[0]
  runs=[(int(g[0]),int(g[-1])) for g in np.split(yy,np.where(np.diff(yy)!=1)[0]+1) if len(g)>1]
  opts=[]
  for top,bot in runs:
   thick=bot-top+1
   if thick>h*.52 or thick<1.5:continue
   c=.8*abs((top+bot)/2-prior[j])+.25*abs(thick-h*.22)
   opts.append((top,bot,c))
  opts.append((prior[j]-2.,prior[j]+2.,9.5))
  track.append(opts)
 hist=[];cost=np.array([p[2] for p in track[0]])
 for prev,cur in zip(track,track[1:]):
  links=np.array([[abs(q[0]-s[0])*.82+abs(q[1]-s[1])*.79 for q in prev] for s in cur])+cost
  hist.append(links.argmin(1));cost=links.min(1)+np.array([q[2] for q in cur])
 idx=int(cost.argmin());sel=[track[-1][idx]]
 for j,back in reversed(list(enumerate(hist))):
  idx=back[idx];sel.append(track[j][idx])
 sel=list(reversed(sel));valid=np.array([q[2]!=9.5 for q in sel]);t=np.linspace(-.14,1.14,len(xs))
 if valid.sum()<len(t)*.48:return
 edges=np.array(sel)[:,:2];xs8=x0+TS*(x1-x0)
 uv=field(p);A=np.array(p['crown']);k=(p['chin'][1]-A[1])/300.
 def imagepts(Y):return np.round(np.stack([xs8,Y],axis=1)*k+A-np.array([170,12])*k,3).tolist()
 result={}
 for j,kname in enumerate(['Top','Bottom']):
  ys=np.interp(t,t[valid],edges[valid,j]);ys=median_filter(ys,3);out=np.interp(TS,t,ys)
  # If the source goes behind hair, a short taper at each end is a less
  # invasive continuation than using the bottom edge of an overlapping bang.
  result[kname]=imagepts(out)
 return result
def main():
 im=Image.open(sys.argv[1]);P=load(sys.argv[2]);out={}
 for a in (0,30,45,56,60,90):
  p=P[str(a)];A=np.array(crop(panel(im,a),p));out[str(a)]={}
  for eye in ['near','far']:
   if eye+'ApertureL' in p:
    o=trace(A,p,eye)
    if o:out[str(a)][eye]=o
 Path(sys.argv[3]).write_text(json.dumps(out,separators=(',',':'))+'\n')
if __name__=='__main__':main()
