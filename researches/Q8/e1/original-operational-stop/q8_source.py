"""Known actual source-native facial decoder + calibrated visible group measurement.
Source-only uses real author clip times. Candidate forward inputs later are predictions.
No automatic segmentation. All source materials explicitly double-sided/OPAQUE."""
import ctypes as ct
import hashlib,json,time
from pathlib import Path
import numpy as np
from posed_glb import PosedGLB,join
from render_views import Camera,raster
D=Path(__file__).resolve().parent
CONTROLS=('Joy','Blink','ClosedSmile','CalmGaze')
PURE=('Joyful smile','Natural blink','Closed-lip smile','Calm gaze')
HELD=('Eyes closed smile','Closed-lip eye smile','Calm closed-lip smile')
YAW=(0,45,-35,65)
CENTER=(0.,1.5981758361121825,.00013990925526646825)
SPAN=.46065729682871753;SIZE=512
SOURCE_SHA='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
def H(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text())
def write(p,o):
 with Path(p).open('x')as f:json.dump(o,f,indent=2,allow_nan=False);f.write('\n')
def native_profile(model,clip,t):
    """Read original actual native author weight channels, group by linked semantic name.
    Never called on held controls before independent evaluator release."""
    m=model._at_time(clip,t);q={}
    for (n,path),v in m.items():
        assert path=='weights'
        for name,w in zip(model.morph_names(n),v):
            if name in q:assert abs(float(w)-q[name])<1e-6
            q[name]=float(w)
    if 'GazeUp' in q:assert abs(q['GazeUp'])<1e-7
    return np.array([q.get(k,0.)for k in CONTROLS],float)
class Native:
    def __init__(self,source=D/'source.glb'):
        tic=time.monotonic();assert H(source)==SOURCE_SHA
        self.m=PosedGLB(source);m=self.m
        self.schem=js(D/'source-only-qualification.json')
        self.names=list(self.schem['groups'])
        self.groups={v['name']+'/'+str(0):i+1 for i,k in enumerate(self.names)for v in self.schem['groups'][k]}
        self.groups[self.schem['source_head_owner']['name']+'/0']=13
        assert all(z.get('alphaMode','OPAQUE')=='OPAQUE'and z.get('doubleSided',False)for z in m.doc['materials'])
        P0=m.parts();self.part_names=[p.name for p in P0]
        assert set(self.groups)<=set(self.part_names)
        assert all(p.two_sided for p in P0)
        self.P,self.F,self.partid=join(P0);self.F=self.F.astype(np.int32)
        self.lengths=[len(x.points)for x in P0];self.vertex_ends=np.cumsum([0]+self.lengths)
        self.groupid=np.array([self.groups.get(k,0) for k in self.part_names],np.int32)[self.partid]
        self.B=[]
        # Native pure real authored peak, no synthetic target endpoint.
        for k,cl in zip(CONTROLS,PURE):
            ts=self.schem['clips'][cl]['pure_development_only_native_key_times']
            t=next(t for t in ts if abs(native_profile(m,cl,t)[CONTROLS.index(k)]-1)<1e-7)
            q,ff=self.read_actual(cl,t)
            self.B.append(q-self.P)
        self.B=np.asarray(self.B)
        self.changed=np.any(self.B!=0,axis=(0,2));self.changed_faces=np.any(self.changed[self.F],axis=1)
        self.views={}
        for yaw in YAW:
            c=Camera(CENTER,SPAN,yaw,0,size=(SIZE,SIZE));q=c(self.P)
            dq=np.array([c(self.P+b)-q for b in self.B])
            lo=q+np.minimum(dq,0).sum(0);hi=q+np.maximum(dq,0).sum(0)
            # Linear decoder and orthographic camera: conservative complete projection bounds
            # on the entire coefficient box, including all ordinary source occlusion.
            # Actual author held CalmGaze may be >1? protocol gate abstains outside [0,1].
            sel=np.flatnonzero((lo[self.F][:,:,:2].min(1)<=SIZE+.5+1e-7).all(1)&(hi[self.F][:,:,:2].max(1)>=-.5-1e-7).all(1))
            vertices=np.unique(self.F[sel])
            ff=np.searchsorted(vertices,self.F[sel]).astype(np.int32)
            assert np.array_equal(vertices[ff],self.F[sel])
            self.views[yaw]={'camera':c,'original_faces':sel,'vertices':vertices,'F':ff,'group':self.groupid[sel],'Q':np.ascontiguousarray(q[vertices]),'B':np.ascontiguousarray(dq[:,vertices])}
        lib=ct.CDLL(str(D/'owner_raster.so'))
        f=lib.owner_raster;f.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p];f.restype=None
        self.r=f
        self.neutral_area={}
        for yaw in YAW:
            z=self.render(np.zeros(4),yaw)[0]
            self.neutral_area[yaw]=int((z>0).sum())
            assert self.neutral_area[yaw]>100
        self.init_seconds=time.monotonic()-tic
    def read_actual(self,clip,t):
        parts=self.m.parts(clip=clip,time=t)
        assert [x.name for x in parts]==self.part_names
        p,f,_=join(parts)
        assert np.array_equal(f,self.F)
        return p,f
    def points(self,c):
        a=np.asarray(c,float);assert a.shape==(4,)and np.isfinite(a).all()and np.all(a>=0)and np.all(a<=1)
        return self.P+np.einsum('i,ivd->vd',a,self.B,optimize=False)
    def render(self,c,yaw,actual=None,canonical=False):
        v=self.views[yaw]
        if actual is None:
            assert np.all(np.asarray(c)>=0)and np.all(np.asarray(c)<=1)
            q=v['Q']+np.einsum('i,ivd->vd',c,v['B'],optimize=False)
        else:q=v['camera'](actual[v['vertices']])
        q=np.ascontiguousarray(q,np.float64)
        if canonical:
            h,_,dep=raster(q,v['F'],(SIZE,SIZE),one_sided=False)
            ids=np.full((SIZE,SIZE),-1,np.int32);good=h>=0;ids[good]=v['group'][h[good]]
            return ids,dep,h
        dep=np.full((SIZE,SIZE),-np.inf,np.float64);hit=np.full((SIZE,SIZE),-1,np.int32);ids=hit.copy()
        self.r(SIZE,q.ctypes.data,v['F'].ctypes.data,len(v['F']),v['group'].ctypes.data,dep.ctypes.data,hit.ctypes.data,ids.ctypes.data)
        return ids,dep,hit
    def features_from_mask(self,z,yaw):
        # Fixed neutral visible head+face-group pixel-count normalization, x/y
        # are normalized screen coordinates. For absent groups the true measured
        # count AND raw moments are zero (no invented centroid).
        f=[];counts=[]
        for i in range(1,13):
            y,x=np.where(z==i);n=len(x);counts.append(n)
            f.extend([n/self.neutral_area[yaw],np.sum((x+.5-SIZE/2)/(SIZE/2))/self.neutral_area[yaw],np.sum((y+.5-SIZE/2)/(SIZE/2))/self.neutral_area[yaw]])
        return np.asarray(f),counts
    def features(self,c,actual=None):
        f=[];counts=[];masks={}
        for yaw in YAW[:2]:
            z,dep,h=self.render(c,yaw,actual)
            k,n=self.features_from_mask(z,yaw);f.extend(k);counts.append(n);masks[yaw]=z
        return np.asarray(f),np.asarray(counts),masks
