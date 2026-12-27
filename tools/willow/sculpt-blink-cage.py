"""Fixed physical blink endpoint on R36b socket, same editable topology.
Dual true rings approach a small nondegenerate closed slit. The eyelid is
raised over the fixed optical surfaces, not replaced by a painted line.
"""
import json,math
from pathlib import Path
p=Path(__file__).resolve().parents[2]/'scratch/willow/profile'
d=json.loads((p/'head-expression-cage.json').read_text());v=[r.copy()for r in d['neutral']];eye=json.loads((p/'eye-sculpt-deltas.json').read_text())
for i,*xyz in eye['deltas']:v[i]=[a+b for a,b in zip(v[i],xyz)]
seed=json.loads((p/'head-seat-vertices.json').read_text());st=json.loads((p/'head-seat-topology.json').read_text());N=st['sectors']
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
delta={};cx=.0467;ey=1.5658;rx=.0238*.86
for loop in d['eyelidLoops']:
 rim=set(loop);support=set.union(*(neighbors[i]for i in rim))-rim
 assert (len(rim),len(support))==(18,18)
 for i in loop:
  x,y,z=v[i];u=max(-1,min(1,(abs(x)-cx)/rx));mid=ey+.003*u
  a=max(0,1-u*u);side=1 if y>=mid else -1
  # A cheerful shallow arch with a deliberately tiny physical gap, zero
  # degenerate closure triangles. Real dark eyelid occludes this final slit.
  target=ey-.004+.002*u+.0032*a+side*.00014*max(.04,a)**.65
  # Lift the physical skin in front of the fixed iris/sclera as it moves.
  zz=depth(x,target)+.0038
  delta[i]=[0,round(target-y,8),round(zz-z,8)]
 for i in support:
  x,y,z=v[i];linked=sorted(neighbors[i]&rim);assert len(linked)==1,(i,linked)
  dy=delta[linked[0]][1]*.36;yy=y+dy;zz=depth(x,yy)+(z-depth(x,y))+.0012
  delta[i]=[0,round(dy,8),round(zz-z,8)]
data={'version':'willow-r37-fixed-blink','observedTimeSeconds':1.20,'reference':'Original film closed joyful eyes at approximate oblique yaw; fixed role geometry sculpt, not a view-directed correction.','deltas':[[i,*delta[i]]for i in sorted(delta)]}
(p/'blink-sculpt-deltas.json').write_text(json.dumps(data,indent=2)+'\n');print('explicit blink cage:',len(delta),'role rim/support control offsets')
