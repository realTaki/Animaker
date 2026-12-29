"""Source-only actual native hair multi-lobe section inventory. Not a fitted candidate."""
import numpy as np
import json
from scipy.signal import find_peaks
from pathlib import Path
S=Path('${ANIMAKE_HAIR_SOURCE_QUALIFICATION}/private-native-hair.npz')
d=np.load(S);P=d['P']*1000;F=d['F'];L=d['physical_label']
def cut(P,F,y):
 T=P[F];out=[]
 for tr in T:
  q=[]
  for i in [0,1,2]:
   a,b=tr[i],tr[(i+1)%3]
   if (a[1]<y<b[1]) or (b[1]<y<a[1]):
    f=(y-a[1])/(b[1]-a[1]);q.append((a+f*(b-a))[[0,2]])
  if len(q)==2:out.append(q)
 return np.asarray(out)
def env(seg,rot):
 # rotate actual horizontal section, find visible near-side envelope sampled across whole.
 th=np.deg2rad(rot);R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
 Q=seg@R.T;lo=Q[:,:,0].min();hi=Q[:,:,0].max();xs=np.linspace(lo+.02*(hi-lo),hi-.02*(hi-lo),129);z=[]
 for x in xs:
  a,b=Q[:,0],Q[:,1];p=(a[:,0]<=x)&(x<=b[:,0])|(b[:,0]<=x)&(x<=a[:,0]);p&=abs(a[:,0]-b[:,0])>1e-8
  if not p.any():z.append(np.nan);continue
  f=(x-a[p,0])/(b[p,0]-a[p,0]);z.append(np.max(a[p,1]+f*(b[p,1]-a[p,1])))
 z=np.asarray(z)
 if not np.isfinite(z).all():return None
 # Interior valley must have one real preceding and one following local maxima, each distinct support width.
 peaks,_=find_peaks(z,prominence=.6,distance=12);v,_=find_peaks(-z,prominence=.6,distance=12)
 cand=[]
 for i in v:
  for l in peaks[peaks<i-8]:
   for r in peaks[peaks>i+8]:
    depth=min(z[l],z[r])-z[i];width=xs[r]-xs[l]
    if depth>=.8 and width>=8 and 10<=l<i<r<=118:
     cand.append((depth,float(width),i/128,l/128,r/128))
 return max(cand,default=None)
out={}
for k in sorted(set(L)):
 ff=F[L==k];p=P[np.unique(ff)];ys=np.linspace(p[:,1].min(),p[:,1].max(),19)[2:-2]
 if len(ff)<200 or np.ptp(ys)<20 or k in [6,7]:continue
 sections=[cut(P,ff,y) for y in ys]
 for deg in [0,45,90,135,180,225,270,315]:
  m=[env(s,deg) if len(s)>0 else None for s in sections]
  n=sum(t is not None for t in m);run=0;best=[]
  for i,t in enumerate(m):
   if t is not None:run+=1
   else:
    if run:best.append((i-run,i-1,run))
    run=0
  if run:best.append((len(m)-run,len(m)-1,run))
  if n>=4:
   b=max(best,key=lambda x:x[2]);subset=m[b[0]:b[1]+1];print(k,len(ff),deg,'n',n,'run',b,'D',round(np.median([t[0]for t in subset]),2),'width',round(np.median([t[1]for t in subset]),2),'v',np.round([t[2]for t in subset],2))
   out[f'{k}/{deg}']={'T':len(ff),'valid':n,'longestConsecutive':list(b),'depthMedian_mm':float(np.median([t[0]for t in subset])),'widthMedian_mm':float(np.median([t[1]for t in subset])),'valley normalized projected width':[t[2]for t in subset]}
Path('source-scout.json').write_text(json.dumps(out,indent=2))
