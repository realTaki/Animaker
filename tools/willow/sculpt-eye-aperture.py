"""R36 real low-cage eye edit, guided by manually observed 11.00s front.
Keep the R35c authored mouth topology and each Joy point correspondence.
Explicit role-specific XYZ offsets are applied identically to both endpoints;
hair keeps sampling the previous immutable scalp reference.
"""
import math,json
from pathlib import Path
p=Path(__file__).resolve().parents[2]/'scratch/willow/profile'
d=json.loads((p/'head-expression-cage.json').read_text());v=d['neutral'];seed=json.loads((p/'head-seat-vertices.json').read_text());st=json.loads((p/'head-seat-topology.json').read_text());N=st['sectors']
# Reproduce the seat used by the original R4 eye authoring.
for r in range(10,16):
 for sign in (1,-1):
  i=r*N+(1 if sign==1 else N-1);a=seed[r*N];b=seed[i];u=.016/abs(b[0]);seed[i]=[sign*.016,b[1],a[2]+u*(b[2]-a[2])]
rows=[seed[r*N][1] for r in range(st['rings'])]
def depth(x,y):
 x=abs(x);i=next(i for i in range(len(rows)-1) if rows[i]<=y<=rows[i+1]);u=(y-rows[i])/(rows[i+1]-rows[i])
 def row(r):
  pts=seed[r*N:r*N+9];j=next((j for j in range(8) if pts[j][0]<=x<=pts[j+1][0]),7);a,b=pts[j:j+2];s=max(0,min(1,(x-a[0])/max(1e-9,b[0]-a[0])));return a[2]+s*(b[2]-a[2])
 return row(i)*(1-u)+row(i+1)*u
neighbors={}
for f in d['faces']:
 for a,b in zip(f,f[1:]+f[:1]):neighbors.setdefault(a,set()).add(b);neighbors.setdefault(b,set()).add(a)
all_deltas={};cx=.0467;ey=1.5658
for loop in d['eyelidLoops']:
 rim=set(loop);support=set.union(*(neighbors[i] for i in rim))-rim;outer=set.union(*(neighbors[i] for i in support))-(rim|support)
 assert (len(rim),len(support),len(outer))==(18,18,18)
 for group,ids in [('rim',rim),('support',support),('outer',outer)]:
  for i in sorted(ids):
   assert v[i]==d['joy'][i], 'Do not touch an independently shaped mouth point'
   x,y,z=v[i];s=1 if x>0 else -1;a=abs(x);mid=ey+.003*(a-cx)/.0238
   low=max(0,min(1,(1.559-y)/.009))
   if group=='rim':
    xx=cx+.86*(a-cx);yy=ey+.003*(xx-cx)/(.0238*.86)+1.12*(y-mid)
   elif group=='support':
    xx=cx+.94*(a-cx);yy=y+.035*(y-mid)-.0036*low
   else:
    xx=a;yy=y-.0055*low
   xx*=s
   # Carry the original sculpt's signed offset from its anatomical seat.
   zz=depth(xx,yy)+(z-depth(x,y))
   if i in all_deltas:raise RuntimeError('Overlapping two independent eye cages')
   all_deltas[i]=[round(xx-x,8),round(yy-y,8),round(zz-z,8)]
data={'version':'willow-r36-vertical-eye-cage','sourceObservation':{'timeSeconds':11.0,'frameSize':[644,804],'leftEyeBoundsXYXY':[210,379,279,442],'leftIrisBoundsXYXY':[234,379,276,441],'irisCentersApproxXY':[[255,410],[395,410]],'note':'Manual approximate visible projected bounds, not intrinsic calibration or hidden mesh.'},'apertureWidthScale':.86,'apertureHeightScale':1.12,'deltas':[[i,*all_deltas[i]] for i in sorted(all_deltas)]}
(p/'eye-sculpt-deltas.json').write_text(json.dumps(data,indent=2)+'\n');print('role sculpt:',len(all_deltas),'editable common endpoint cage offsets')
