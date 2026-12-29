from pathlib import Path
import sys,json,hashlib
import numpy as np
D=Path(__file__).parent
R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dh=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
SRC=R/'dist/willow/willow-wardrobe.glb'
SH='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
def cfg():return json.load(open(D/'qualify-config.json'))
def source():
 assert S(SRC)==SH
 g=PosedGLB(SRC);d=g.doc;c=cfg();raw=list(g.surfaces())
 assert len(raw)==215 and all(len(d['meshes'][d['nodes'][n]['mesh']]['primitives'])==1 and m==0 for n,m,k,f in raw)
 assert len({k for n,m,k,f in raw})==len(raw)
 modes={n:d['materials'][f['material']].get('alphaMode','OPAQUE')for n,m,k,f in raw}
 assert set(modes.values())=={'OPAQUE'}
 by={n:(m,k,f)for n,m,k,f in raw};body=by[c['selectedBodyNode']]
 assert body[1]==c['sourceBodyName'] and sum(n.get('mesh')==d['nodes'][c['selectedBodyNode']]['mesh']for n in d['nodes'])==1
 p=g.parts();assert len(p)==len(raw) and [x.name for x in p]==[k for n,m,k,f in raw]
 z={n:x for (n,m,k,f),x in zip(raw,p)};assert sum(len(x.triangles)for x in p)==326632 and sum(len(x.points)for x in p)==183038
 assert len(z[c['selectedBodyNode']].triangles)==c['sourceBodyT']
 for u in c['sourceOccluderMainGarmentNodes']:assert z[u].two_sided and modes[u]=='OPAQUE'
 clip={x['name']:max(float(g.array(y['input']).max())for y in x['samplers'])for x in d['animations']}
 for ca in c['trainPoses']+c['heldPoses']:
    if ca['clip']:assert 0<=ca['time']<=clip[ca['clip']]
 return g,z,raw
def native(g,raw,c,pose):
 p=g.parts(clip=pose['clip'],time=pose['time']);assert len(p)==len(raw) and [x.name for x in p]==[k for n,m,k,f in raw]
 z={n:x for (n,m,k,f),x in zip(raw,p)};assert all(np.isfinite(x.points).all()for x in p)
 return z
def axes(yaw,pitch):
 y,p=np.radians([yaw,pitch]);d=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)]);r=np.array([np.cos(y),0,-np.sin(y)]);u=np.cross(d,r);assert np.allclose(np.stack([r,u,d])@np.stack([r,u,d]).T,np.eye(3));return np.array([r,u,d])
def camera_list(c,train=True):
 k='train'if train else'held';v=[(y,p)for p in c[k+'PitchDegrees']for y in c[k+'YawDegrees']]
 if train and c['alsoPoles']:v.extend([(0,90),(0,-90)])
 return v
