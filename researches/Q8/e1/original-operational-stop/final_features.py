"""Fixed exact amended 73-feature observation; no training or held acquisition in this module."""
from q8_source import *
class Mouth:
    def __init__(self,native,receipt=None):
        self.n=native;self.rq=receipt or js(D/'mouth-curve-qualification.json');assert self.rq['qualified']
        a=self.rq['actual_crop_camera'];self.c=Camera(a['target_m'],a['picture_height_m'],a['yaw_deg'],a['pitch_deg'],size=(512,512))
        self.width=float(self.rq['actual_ink_extent_width_px']);self.centres=np.asarray(self.rq['actual_fixed_windows_centres_px']);self.half=float(self.rq['actual_fixed_window_halfwidth_px'])
        q=self.c(native.P);dq=np.array([self.c(native.P+b)-q for b in native.B]);lo=q+np.minimum(dq,0).sum(0);hi=q+np.maximum(dq,0).sum(0)
        sel=np.flatnonzero((lo[native.F][:,:,:2].min(1)<=SIZE+.5+1e-7).all(1)&(hi[native.F][:,:,:2].max(1)>=-.5-1e-7).all(1))
        self.verts=np.unique(native.F[sel]);self.F=np.searchsorted(self.verts,native.F[sel]).astype(np.int32);self.group=native.groupid[sel]
        assert len(self.F)==self.rq['actual_crop_face_count'] and np.array_equal(self.verts[self.F],native.F[sel])
        self.mouth_verts=np.unique(native.F[np.isin(native.groupid,[1,2,4])]);self.Q=q[self.verts];self.B=dq[:,self.verts];self.Qm=q[self.mouth_verts];self.Bm=dq[:,self.mouth_verts]
    def render(self,p):
        q=np.ascontiguousarray(self.c(p[self.verts]),np.float64);d=np.full((SIZE,SIZE),-np.inf);h=np.full((SIZE,SIZE),-1,np.int32);z=h.copy()
        self.n.r(SIZE,q.ctypes.data,self.F.ctypes.data,len(self.F),self.group.ctypes.data,d.ctypes.data,h.ctypes.data,z.ctypes.data)
        return z
    def observation(self,p,z):
        return mouth_value(z,self.c(p[self.mouth_verts]),self.centres,self.half,self.width)
def mouth_value(z,qm,centres,half,width):
    if np.any(qm[:,:2]<0)or np.any(qm[:,:2]>SIZE):return None
    roi=np.isin(z,[1,2,4])
    if roi[0].any()or roi[-1].any()or roi[:,0].any()or roi[:,-1].any():return None
    y,x=np.where(z==4);v=[]
    for c in centres:
        a=abs(x+.5-c)<=half
        if not a.any():return None
        v.append(float(np.median(y[a]+.5)))
    return (.5*(v[0]+v[2])-v[1])/width
def actual_features(n,m,p):
    tic=time.monotonic()
    masks=[n.render(None,yaw,actual=p)[0]for yaw in YAW[:2]];mz=m.render(p);render_s=time.monotonic()-tic
    tic=time.monotonic();f=np.concatenate([n.features_from_mask(z,yaw)[0]for z,yaw in zip(masks,YAW[:2])])
    v=m.observation(p,mz)
    feature_s=time.monotonic()-tic
    return (None if v is None else np.r_[f,v]),render_s,feature_s
