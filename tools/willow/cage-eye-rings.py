"""Author a real two-ring eye socket on the measured neutral cage. Y up, forward +Z, metres.
The original seed serves only to seat the optical surface. The resulting cage
has a neck opening and two eyelid opening loops, not a closed mesh painted like eyes.
This is an intentional new topology version, not a same-index shape revision.
"""
from pathlib import Path
import json,math
from collections import Counter
p=Path(__file__).resolve().parents[2]/'scratch/willow/profile'
verts=json.loads((p/'head-seat-vertices.json').read_text()); seed=json.loads((p/'head-seat-topology.json').read_text())
faces=seed['faces']; out=faces.copy(); ids=[]
N=32; cx=.0467; cy=1.5658; ex=.0238
# The inferred frontal centers are +/-46.7 mm and 1.572 m high;
# the observed film's near-frontal frames place the eyes lower, so the
# same R4 connectivity is sculpted toward y=1.566 m. Move the first medial
# edge row inward, sampling the existing surface rather than reshaping the
# external cheek or skull. This makes room for the true smaller eye aperture.
for r in range(10,16):
 for side in (1,-1):
  i=r*N+(1 if side==1 else N-1);a=verts[r*N];b=verts[i]
  t=.016/abs(b[0]);verts[i]=[side*.016,b[1],a[2]+t*(b[2]-a[2])]
def depth(x,y):
    # Bilinear interpolation in the measured front hemi-ring; use physical coordinates.
    x=abs(x)
    rows=[(r,verts[r*N][1]) for r in range(seed['rings'])]
    k=next((i for i in range(len(rows)-1) if rows[i][1]<=y<=rows[i+1][1]),len(rows)-2)
    t=(y-rows[k][1])/(rows[k+1][1]-rows[k][1])
    def row(r):
        pts=verts[r*N:r*N+9]
        j=next((i for i in range(8) if pts[i][0]<=x<=pts[i+1][0]),7)
        a,b=pts[j],pts[j+1];v=max(0,min(1,(x-a[0])/max(1e-9,b[0]-a[0])))
        return a[2]+v*(b[2]-a[2])
    return row(k)*(1-t)+row(k+1)*t
for sign in [1,-1]:
    removed=[faces[r*N+col] for r in range(10,15) for col in (range(1,5) if sign==1 else range(N-5,N-1))]
    edge=Counter((a,b) for f in removed for a,b in zip(f,f[1:]+f[:1]))
    boundary={a:b for a,b in edge if (b,a) not in edge}
    order=[]; i=min(boundary)
    while i not in order:order.append(i);i=boundary[i]
    assert i==order[0] and len(order)==18
    out=[f for f in out if f not in removed]
    loopA=[];loopB=[]
    for i in order:
        x,y,z=verts[i]
        th=math.atan2((y-cy)/.032,(abs(x)-cx)/.036)
        X=sign*(cx+ex*math.cos(th));Y=cy+.003*math.cos(th)+(.020 if math.sin(th)>0 else .0145)*math.copysign(abs(math.sin(th))**(0.78 if math.sin(th)>0 else 1.15),math.sin(th))
        # Two distinct edge-flow bands converge into the aperture; the inner band
        # holds the lid rim just in front of the real optical surface.
        for frac,dz,loop in [(0.52,-.0010,loopA),(1.0,-.0010,loopB)]:
            xx=x+(X-x)*frac; yy=y+(Y-y)*frac
            loop.append(len(verts));verts.append([round(xx,7),round(yy,7),round(depth(xx,yy)+dz,7)])
    for outer,inner in [(order,loopA),(loopA,loopB)]:
        for j in range(len(outer)):
            k=(j+1)%len(outer);out.append([outer[j],outer[k],inner[k],inner[j]])
    ids.append(loopB)
# Compact vertices not used after cutting the eye patches.
used=sorted(set(i for f in out for i in f));remap={i:j for j,i in enumerate(used)}
vertices=[verts[i] for i in used];out=[[remap[i] for i in f] for f in out];ids=[[remap[i] for i in a] for a in ids]
edges=Counter(tuple(sorted((a,b))) for f in out for a,b in zip(f,f[1:]+f[:1]))
assert max(edges.values())==2
bound={e for e,c in edges.items() if c==1}
expected={tuple(sorted((a,b))) for path in [list(range(N)),*ids] for a,b in zip(path,path[1:]+path[:1])}
assert bound==expected,(len(bound),len(expected))
(p/'head-cage-vertices.json').write_text(json.dumps(vertices,indent=0,separators=(',',':'))+'\n')
(p/'head-cage-topology.json').write_text(json.dumps({'version':'willow-r4-eye-sockets','vertexCount':len(vertices),'faces':out,'eyelidLoops':ids,'neckLoop':list(range(N))},indent=0,separators=(',',':'))+'\n')
print('authored:',len(vertices),'vertices',len(out),'faces;',len(ids),'18-vertex real eyelid boundary loops and one neck opening, no non-manifold edges')
