import json,sys,time,hashlib
from pathlib import Path
import numpy as np
D,R=map(Path,sys.argv[1:3]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from mesh_report import mesh_report
from strict_crossing_gate import cross_exact
p=Path(sys.argv[3]);out=Path(sys.argv[4]);m=PosedGLB(p);parts=m.parts();start=time.monotonic()
reports={x.name:mesh_report(x.points,x.triangles) for x in parts}
def group(p,kind):
 f=p.name.split('/')[0]
 return {'hair':f.startswith('hair.'),'head':f in ('head','eye.R','eye.L','mouth'),'body':not f.startswith('hair.') and f not in ('head','eye.R','eye.L','mouth')}[kind]
def arrays(ps):
 p,i,_=join(ps);return p,i
categories={kind:arrays([p for p in parts if group(p,kind)]) for kind in ['head','hair','body']}
cross={}
for a,b in [('head','hair'),('body','hair'),('head','body')]:
 pairs=cross_exact(*categories[a],*categories[b]);cross[a+' x '+b]=len(pairs)
# Pair contact for individual hair panels, not claiming physical seam clearance.
hairparts=[p for p in parts if group(p,'hair')]
perhair=[]
for i,x in enumerate(hairparts):
 for y in hairparts[i+1:]:
  if np.any(x.points.max(0)<y.points.min(0)) or np.any(y.points.max(0)<x.points.min(0)):continue
  n=len(cross_exact(x.points,x.triangles,y.points,y.triangles))
  if n:perhair.append([x.name,y.name,n])
# Check weighted rest-to-peak and return + actual triangle nondegenerate at intermediate keys;
# category clearance evaluated at neutral only, not continuous collision proof.
pose=[]
for anim in m.doc.get('animations',[]):
 name=anim['name']
 for t in [0.,.25,.5,.75,1.]:
  q=m.parts(clip=name,time=t);a,tri,_=join(q);P0,I0,_=join(parts)
  assert np.array_equal(tri,I0)
  d=np.linalg.norm(a-P0,axis=1);triP=a[tri];area=np.linalg.norm(np.cross(triP[:,1]-triP[:,0],triP[:,2]-triP[:,0]),axis=1)
  pose.append({'clip':name,'time':t,'maxDeltaMm':float(d.max()*1000),'countMoved':int(np.sum(d>1e-6)),'finite':bool(np.isfinite(a).all()),'nearZeroDoubleArea':int((area<1e-12).sum())})
dat={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'triangles':sum(len(q.triangles) for q in parts),'parts':reports,'crossCategoriesNeutral':cross,'hairInterpanelPairsNeutral':perhair,'hairInterpanelCrossingsNeutralSum':sum(row[2] for row in perhair),'poses':pose,'seconds':time.monotonic()-start,'scope':'actual GLB PosedGLB readback, strict noncoplanar; head/body/hair intersections among independent parts may include designed overlap but no global clean claim. Pose checks finite/index/return/area only.'};out.write_text(json.dumps(dat,indent=2));print({k:v for k,v in dat.items() if k not in ['parts','poses','hairInterpanelPairsNeutral']})
