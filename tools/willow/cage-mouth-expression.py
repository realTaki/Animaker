"""Author a new editable mouth-aperture topology from Willow's R34 cage.

The original seat/cage remains the separate hair-binding reference. Coordinates
are physical metres, not image pixels. Two authored endpoint cages share one
quad graph; neither is a view-directed facade. Source 0.10/7/11 s visually
supports tiny neutral mouth and broad open U-shaped smile; dimensions are
artistic estimates, not recovered source-camera ground truth.
"""
import json,math
from pathlib import Path
from collections import Counter
p=Path(__file__).resolve().parents[2]/'scratch/willow/profile'
v=json.loads((p/'head-cage-vertices.json').read_text());t=json.loads((p/'head-cage-topology.json').read_text())
seed=json.loads((p/'head-seat-vertices.json').read_text());st=json.loads((p/'head-seat-topology.json').read_text())
N=st['sectors']
assert N==32 and len(v)==t['vertexCount']
# Exactly the three lip bands on either side of the original median seam.
selected={r*N+c for r in (6,7,8) for c in (0,1,2,29,30,31)}
removed=[t['faces'][i] for i in sorted(selected)]
for f in removed:
 assert all(abs(v[i][0])<.058 and 1.487-1e-6<=v[i][1]<=1.534+1e-6 and v[i][2]>.09 for i in f)
edge=Counter((a,b) for f in removed for a,b in zip(f,f[1:]+f[:1]))
boundary={a:b for a,b in edge if (b,a) not in edge}
order=[];i=min(boundary)
while i not in order: order.append(i);i=boundary[i]
assert i==order[0] and len(order)==18
faces=[f.copy() for j,f in enumerate(t['faces']) if j not in selected]
def depth(x,y):
    x=abs(x);rows=[seed[r*N][1] for r in range(st['rings'])]
    k=next(i for i in range(len(rows)-1) if rows[i]<=y<=rows[i+1])
    a=(y-rows[k])/(rows[k+1]-rows[k])
    def row(r):
        pts=seed[r*N:r*N+9]
        j=next((j for j in range(8) if pts[j][0]<=x<=pts[j+1][0]),7)
        q,z=pts[j:j+2];w=max(0,min(1,(x-q[0])/max(1e-9,z[0]-q[0])))
        return q[2]+(z[2]-q[2])*w
    return row(k)*(1-a)+row(k+1)*a
def target(x,y,joy):
    th=math.atan2((y-1.5115)/.025, x/.043)
    c=math.cos(th);s=math.sin(th)
    if joy:
      # Flatten the upper lip arc, flare the corners and round the lower bowl.
      X=.0265*c; Y=1.520+(.0060*abs(s)**.72 if s>0 else -.0275*abs(s)**.82)
    else:
      # An actual small aperture, never a degenerate closed set of triangles.
      X=.0075*c; Y=1.5148-.0012*(1-c*c)+(.0012 if s>0 else .00145)*s
    return X,Y
neutral=[row.copy() for row in v];joy=[row.copy() for row in v];loops=[]
for frac in (.52,1.0):
    loop=[]
    for i in order:
        x,y,z=v[i];loop.append(len(neutral))
        for dst,is_open in ((neutral,False),(joy,True)):
            X,Y=target(x,y,is_open);xx=x+(X-x)*frac;yy=y+(Y-y)*frac
            dst.append([round(xx,7),round(yy,7),round(depth(xx,yy)-.00045*frac,7)])
    loops.append(loop)
for outer,inner in ((order,loops[0]),(loops[0],loops[1])):
    for j in range(len(outer)):
        k=(j+1)%len(outer);faces.append([outer[j],outer[k],inner[k],inner[j]])
used=sorted(set(i for f in faces for i in f));remap={i:j for j,i in enumerate(used)}
faces=[[remap[i] for i in f] for f in faces];paths=[[remap[i] for i in path] for path in [t['neckLoop'],*t['eyelidLoops'],loops[-1]]]
edges=Counter(tuple(sorted((a,b))) for f in faces for a,b in zip(f,f[1:]+f[:1]))
assert max(edges.values())==2
assert {e for e,c in edges.items() if c==1}=={tuple(sorted((a,b))) for path in paths for a,b in zip(path,path[1:]+path[:1])}
result={'version':'willow-r35-physical-mouth','vertexCount':len(used),'faces':faces,'neckLoop':paths[0],'eyelidLoops':paths[1:3],'mouthLoop':paths[3],'neutral':[neutral[i] for i in used],'joy':[joy[i] for i in used]}
(p/'head-expression-cage.json').write_text(json.dumps(result,indent=0,separators=(',',':'))+'\n')
print('Authored:',len(used),'vertices',len(faces),'quad faces;',list(map(len,paths)),'boundary-loop sizes')
