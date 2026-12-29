"""Actual source Manju tight return arch and temple curls. Fixed source
center/rail guide curve family, radius-aware cross section (offset half-width
<=0.60 local centerline curvature radius), no source hidden truth. Only
four temple curls and the existing ahoge; all other actual guides exact."""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import PchipInterpolator,CubicSpline
from scipy.ndimage import minimum_filter1d,gaussian_filter1d
from eye_contract import front_depth
D=Path(__file__).parent;d=json.loads((D/'hair-guides-v4.json').read_text());m=json.loads((D/'hair-mesh-v4.json').read_text())
P=[];F=[];off=0
for a in m['results']:
 if not a['category'].startswith('crown'):continue
 p=np.array(a['mesh']['P']);f=np.array(a['mesh']['F']);P.append(p);F.append(f+off);off+=len(p)
P=np.concatenate(P);F=np.concatenate(F);PV=P[:,[0,2,1]]
def top(x,z):return float(front_depth(PV,F,np.array([[x,z]]))[0])
def unit(x):return x/max(1e-14,np.linalg.norm(x))
def radii(C):
 r=np.full(len(C),np.inf)
 for k in range(1,len(C)-1):
  a,b,c=C[k-1:k+2];u=np.linalg.norm(b-a);v=np.linalg.norm(c-b);w=np.linalg.norm(c-a);area=np.linalg.norm(np.cross(b-a,c-a));r[k]=u*v*w/max(2*area,1e-15)
 return r
def limited(C,w):
 r=radii(C);q=np.minimum(1,np.divide(1.20*r,w,out=np.ones(len(w)),where=w>1e-9));q=np.clip(q,0.10,1.);q[0]=q[-1]=1
 # Apply neighbor minimum before fairing (never exceed local curvature bound).
 f=gaussian_filter1d(minimum_filter1d(q,3,mode='nearest'),.7,mode='nearest');f=np.minimum(q,f);f[0]=f[-1]=1
 return w*f,f,r
changes=[]
for l in d['locks']:
 if l['name'].startswith('temple.'):
  A=np.array(l['railLeft']);B=np.array(l['railRight']);C=(A+B)/2;w=np.linalg.norm(B-A,axis=1);nw,f,r=limited(C,w)
  l['railLeft']=(C+(A-C)*f[:,None]).tolist();l['railRight']=(C+(B-C)*f[:,None]).tolist();l['frontHeight']=(np.array(l['frontHeight'])*f).tolist();l['backDepth']=(np.array(l['backDepth'])*f).tolist()
  changes.append(dict(name=l['name'],changedStations=int((f<.999).sum()),minWidthScale=float(f.min()),maxWidthChangeMm=float((w-nw).max()*1000)))
 elif l['name']=='ahoge.returning-arch':
  # Actual source visible arch f0 raw x/y guide with narrow source stroke.
  # Both terminal points seeded by actual dark exterior top ray, not
  # repeated common crown apex or floating arbitrary root.
  px=d['sourceGauge']['pixelsPerMeter'];x0=d['sourceGauge']['frontAxisPx'];yy=d['sourceGauge']['topY'];y0=d['sourceGauge']['topRawY']
  ctrl=[(384,96,-.014,0),(376,79,-.010,.0095),(362,70,-.007,.0097),(350,67,-.005,.0087),(344,76,-.001,.0080),(345,90,.003,.0060),(350,101,.005,0)]
  C0=np.array([[(x-x0)/px,yy-(y-y0)/px,z]for x,y,z,w in ctrl]);ww=np.array([w for x,y,z,w in ctrl])
  hits=[]
  for k in [0,len(C0)-1]:
   h=top(C0[k,0],C0[k,2]);assert np.isfinite(h);C0[k,1]=h+.00028;hits.append(h)
  arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C0,axis=0),axis=1))];t=np.unique(np.r_[np.linspace(0,arc[-1],51),arc]);C=CubicSpline(arc,C0,axis=0,bc_type='natural')(t);w=np.maximum(PchipInterpolator(arc,ww)(t),0);w[0]=w[-1]=0
  w,f,r=limited(C,w);N=np.tile([0,0,1],(len(C),1));A=[];B=[]
  for k,p in enumerate(C):
   v=unit(C[min(k+1,len(C)-1)]-C[max(0,k-1)]);ax=unit(np.cross(N[k],v));A.append(p-w[k]*ax/2);B.append(p+w[k]*ax/2)
  A=np.array(A);B=np.array(B);A[0]=B[0]=C[0];A[-1]=B[-1]=C[-1]
  s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))];s=s/s[-1]
  l.update(stations=s.tolist(),railLeft=A.tolist(),railRight=B.tolist(),normalHints=N.tolist(),frontHeight=np.minimum(w*.14,.0016).tolist(),backDepth=np.minimum(w*.09,.0011).tolist(),sourceControls=ctrl)
  changes.append(dict(name=l['name'],sourceControlCount=len(ctrl),actualTopSupportHitsM=hits,actualRootTipClearanceMM=.28,minWidthScale=float(f.min()),sampleRows=len(C)))
d['actualCurvatureCorrection']=changes;(D/'hair-guides-v5.json').write_text(json.dumps(d,indent=2)+'\n');print(changes)
