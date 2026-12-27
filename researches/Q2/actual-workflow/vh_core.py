"""Private prototype, no source data: calibrated projection -> actual visual hull.

Projection matrices map physical/common-grid XYZ to pixel-centred (u, v)
homogeneous coordinates. Caller owns calibration, mask, field of view and
occlusion. Surface from silhouettes is an outer support hypothesis, not
unique 3D geometry. Out-of-frame carving only allowed for explicitly complete
object-in-frame captures; unknown pixels are possible foreground not evidence.
"""
from pathlib import Path
import json,struct,hashlib
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd
from vtkmodules.vtkCommonDataModel import vtkImageData,vtkPolyData,vtkCellArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkFiltersCore import vtkMarchingCubes,vtkQuadricDecimation,vtkImplicitPolyDataDistance
from vtkmodules.vtkFiltersModeling import vtkSelectEnclosedPoints
from vtkmodules.util import numpy_support as ns
@dataclass
class Grid:
    axes: tuple
    @property
    def shape(self):return tuple(len(a)for a in self.axes)
    @property
    def step(self):return float(self.axes[0][1]-self.axes[0][0])
def ortho_yaw_elev(yaw,elevation,center=(320,320)):
    t,p=np.deg2rad([yaw,elevation]);s,c=np.sin(t),np.cos(t);u,v=np.sin(p),np.cos(p)
    return np.array([[c,0,-s,center[0]],[u*s,v,u*c,center[1]],[0,0,0,1]],np.float64)
def project(points,m):
    h=np.c_[points,np.ones(len(points))]@m.T
    if np.any(h[:,2]<=0):raise ValueError('nonpositive camera homogeneous depth')
    return h[:,:2]/h[:,2:]
def signed_possible(mask,unknown=None):
    a=np.asarray(mask)
    if a.ndim!=2 or a.dtype!=bool or not len(a)or not a.shape[1]:raise ValueError('2D observed boolean foreground required')
    if unknown is not None:
        u=np.asarray(unknown)
        if u.dtype!=bool or u.shape!=a.shape:raise ValueError('invalid unknown region')
        a=a|u
    if not a.any()or a.all():raise ValueError('unusable empty/all possible silhouette')
    return (nd.distance_transform_edt(a)-nd.distance_transform_edt(~a)).astype(np.float32)
def projected_support(grid,mask,m,*,unknown=None,complete_in_frame=False):
    m=np.asarray(m,dtype=float)
    if m.shape!=(3,4)or not np.isfinite(m).all():raise ValueError('finite 3x4 pixel projection required')
    a=signed_possible(mask,unknown)
    if complete_in_frame and (mask[0].any()or mask[-1].any()or mask[:,0].any()or mask[:,-1].any()):raise ValueError('complete-object assertion conflicts with boundary mask')
    X,Y,Z=np.meshgrid(*grid.axes,indexing='ij',sparse=True)
    def row(i):
        x,y,z,d=m[i];return x*X+y*Y+z*Z+d
    H=row(2)
    if np.any(H<=0)or not np.isfinite(H).all():raise ValueError('grid crosses camera plane')
    U=row(0)/H;V=row(1)/H;U,V=np.broadcast_arrays(U,V)
    outside=(U<0)|(U>a.shape[1]-1)|(V<0)|(V>a.shape[0]-1)
    if outside.any()and not complete_in_frame:raise ValueError('grid outside camera frame is unobserved; explicitly bound grid or handle unknown')
    return nd.map_coordinates(a,[V.ravel(),U.ravel()],order=1,mode='constant',cval=-max(a.shape)).reshape(grid.shape)
def integrate_supports(supports,q=0):
    if not len(supports)or not 0<=q<.5:raise ValueError('finite support list and 0<=q<.5 required')
    if any(not np.isfinite(a).all()for a in supports):raise ValueError('nonfinite/unobserved field')
    if q==0:return np.minimum.reduce(supports)
    k=min(len(supports)-1,int(np.floor(q*len(supports))))
    return np.partition(np.stack(supports),k,axis=0)[k]
def extract(field,grid):
    # A physical crop is separate. Never silently fabricate a cap for
    # positive points reaching a finite reconstruction domain boundary.
    if any(np.any(np.take(field,i,axis=a)>=0)for a in range(3)for i in [0,field.shape[a]-1]):raise ValueError('positive occupancy reaches grid boundary: widen or specify physical clip')
    im=vtkImageData();im.SetDimensions(*field.shape);im.SetOrigin(*(float(x[0])for x in grid.axes));im.SetSpacing(*([grid.step]*3));im.GetPointData().SetScalars(ns.numpy_to_vtk(field.ravel(order='F'),deep=True))
    mc=vtkMarchingCubes();mc.SetInputData(im);mc.SetValue(0,0.);mc.ComputeNormalsOff();mc.ComputeGradientsOff();mc.Update()
    return poly_arrays(mc.GetOutput())
def poly_arrays(poly):
    P=ns.vtk_to_numpy(poly.GetPoints().GetData()).copy();f=ns.vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1,4);assert np.all(f[:,0]==3);I=f[:,1:].astype(np.int32).copy()
    t=P[I]
    if np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()<0:I=I[:,[0,2,1]]
    return P,I
def polydata(p,t):
    pts=vtkPoints();pts.SetData(ns.numpy_to_vtk(np.asarray(p,np.float32),deep=True));co=vtkCellArray();co.SetCells(len(t),ns.numpy_to_vtkIdTypeArray(np.c_[np.full(len(t),3,dtype=np.int64),t.astype(np.int64)].ravel(),deep=True));pd=vtkPolyData();pd.SetPoints(pts);pd.SetPolys(co);return pd
def simplify(p,t,target):
    if len(t)<=target:return p,t
    dec=vtkQuadricDecimation();dec.SetInputData(polydata(p,t));dec.SetTargetReduction(1-target/len(t));dec.VolumePreservationOn();dec.Update();return poly_arrays(dec.GetOutput())
def topology(p,t):
    A=np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)*.5
    e=np.sort(np.r_[t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]],axis=1);_,n=np.unique(e,axis=0,return_counts=True)
    return {'vertices':len(p),'triangles':len(t),'boundaryEdges':int((n==1).sum()),'nonManifoldEdges':int((n>2).sum()),'exactZeroArea':int((A==0).sum()),'nearZeroArea':int((A<1e-8).sum())}
def glb_roundtrip(path,p,t,px_per_m):
    # normalized grid X lateral/Y down/Z forward -> ordinary glTF Y up.
    P=np.c_[p[:,0],-p[:,1],p[:,2]].astype(np.float64)/px_per_m;P=P.astype('<f4');I=t[:,[0,2,1]].astype('<u4')
    n=np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]]);N=np.zeros_like(P)
    for a in range(3):np.add.at(N,I[:,a],n)
    N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-12);N=N.astype('<f4')
    buf=b'';views=[];acc=[]
    for a,kind,comp in [(P,'VEC3',5126),(N,'VEC3',5126),(I.ravel(),'SCALAR',5125)]:
        views.append(dict(buffer=0,byteOffset=len(buf),byteLength=a.nbytes));buf+=a.tobytes();buf+=b'\0'*((-len(buf))%4)
        g=dict(bufferView=len(views)-1,componentType=comp,count=len(a),type=kind)
        if len(acc)==0:g.update(min=P.min(0).tolist(),max=P.max(0).tolist())
        acc.append(g)
    j=dict(asset=dict(version='2.0',generator='Private calibrated visual hull diagnostic'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,NORMAL=1),indices=2,material=0)])],materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[.67,.67,.67,1],metallicFactor=0,roughnessFactor=.9))],buffers=[dict(byteLength=len(buf))],bufferViews=views,accessors=acc)
    b=json.dumps(j,separators=(',',':')).encode();b+=b' '*((-len(b))%4)
    out=struct.pack('<III',0x46546c67,2,12+8+len(b)+8+len(buf))+struct.pack('<I4s',len(b),b'JSON')+b+struct.pack('<I4s',len(buf),b'BIN\0')+buf;Path(path).write_bytes(out)
    raw=Path(path).read_bytes();k=struct.unpack_from('<I',raw,12)[0];d=json.loads(raw[20:20+k]);bb=raw[28+k:]
    def acc(i):
        a=d['accessors'][i];v=d['bufferViews'][a['bufferView']];nc={'VEC3':3,'SCALAR':1}[a['type']];dt=np.dtype({5126:'<f4',5125:'<u4'}[a['componentType']])
        return np.ndarray((a['count'],nc),dt,bb,v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',dt.itemsize*nc),dt.itemsize))
    q=acc(0).astype(float)*px_per_m;q[:,1]*=-1;faces=acc(2).reshape(-1,3)[:,[0,2,1]]
    assert np.array_equal(faces,t)and np.max(abs(q-p))<.001
    return q,faces,hashlib.sha256(raw).hexdigest()
def sample_surface(p,t,n=2048,seed=118):
    rg=np.random.default_rng(seed);P=p[t];area=np.linalg.norm(np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]),axis=1)
    i=rg.choice(len(t),n,p=area/area.sum());r=rg.random((n,2));s=np.sqrt(r[:,0]);w=np.c_[1-s,s*(1-r[:,1]),s*r[:,1]]
    return np.einsum('nij,ni->nj',P[i],w)
def surface_distance(p,t,g,f,n=2048,regions=(-65,95)):
    a=vtkImplicitPolyDataDistance();a.SetInput(polydata(p,t));b=vtkImplicitPolyDataDistance();b.SetInput(polydata(g,f))
    x=sample_surface(p,t,n);y=sample_surface(g,f,n)
    d0=np.array([abs(b.EvaluateFunction(q))for q in x]);d1=np.array([abs(a.EvaluateFunction(q))for q in y])
    def report(x):return dict(n=len(x),mean=float(x.mean()),p50=float(np.quantile(x,.5)),p95=float(np.quantile(x,.95)))if len(x)else {}
    o=dict(candidate_to_truth=report(d0),truth_to_candidate=report(d1),symmetric=report(np.r_[d0,d1]))
    def region(p):return np.digitize(p[:,1],regions)
    o['fixedHeightBands']={k:report(np.r_[d0[region(x)==i],d1[region(y)==i]])for i,k in enumerate(['upper','midface','lower'])}
    return o
def ridge_metrics(p,t):
    from collections import defaultdict
    adj=defaultdict(list)
    n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
    for i,row in enumerate(t):
        for a,b in zip(row,np.roll(row,-1)):adj[tuple(sorted([int(a),int(b)]))].append(i)
    e=np.array([k for k,a in adj.items()if len(a)==2]);a=np.array([adj[tuple(k)]for k in e]);D=p[e[:,1]]-p[e[:,0]];L=np.linalg.norm(D,axis=1);cos=np.clip(np.sum(n[a[:,0]]*n[a[:,1]],axis=1),-1,1);ang=np.degrees(np.arccos(cos));h=np.abs(D[:,1])/np.maximum(L,1e-12)<=np.sin(np.deg2rad(15))
    def q(vals,w):
        ii=np.argsort(vals);return float(vals[ii[np.searchsorted(np.cumsum(w[ii]),.95*w.sum())]])
    def summ(m):return dict(edges=int(m.sum()),length=float(L[m].sum()),lengthWeightedP95Deg=q(ang[m],L[m]),lengthFractionTurnAbove15=float(L[m&(ang>15)].sum()/L[m].sum()))if m.any()else {}
    return {'all':summ(np.ones_like(h)),'horizontal':summ(h),'other':summ(~h)}
def actual_inside(grid,parts):
    X,Y,Z=np.meshgrid(*grid.axes,indexing='ij');p=np.stack([X.ravel(),Y.ravel(),Z.ravel()],axis=1).astype(np.float32)
    pts=vtkPoints();pts.SetData(ns.numpy_to_vtk(p,deep=True));cloud=vtkPolyData();cloud.SetPoints(pts);out=np.zeros(len(p),bool)
    for pv,pt in parts:
        fn=vtkSelectEnclosedPoints();fn.SetInputData(cloud);fn.SetSurfaceData(polydata(pv,pt));fn.SetTolerance(1e-8);fn.Update();sel=ns.vtk_to_numpy(fn.GetOutput().GetPointData().GetArray('SelectedPoints')).astype(bool)
        out|=sel
    return out.reshape(grid.shape)

def actual_inside_slices(grid,parts, *, eps=1e-5):
    """Deterministic parity of actual closed triangle intersections.
    Slice at y+eps and ray through z+sqrt(2)*eps to avoid exact source vertex
    or seam hits. No morphology or mesh modification, union closed components.
    Raise on an odd number of crossings, not treat an unknown ray as inside.
    """
    xs,ys,zs=grid.axes;zq=zs.astype(float)+eps*np.sqrt(2)
    union=np.zeros(grid.shape,bool);odd=[]
    for pi,(p,t) in enumerate(parts):
        p=np.asarray(p,dtype=float);tri=p[t];minimum=tri[:,:,1].min(1);maximum=tri[:,:,1].max(1)
        occupied=np.zeros(grid.shape,bool)
        for j,y0 in enumerate(ys):
            y=float(y0)+eps;q=tri[(minimum<y)&(maximum>y)];out=np.zeros((len(q),2,2),float);n=np.zeros(len(q),int)
            for a,b in ((0,1),(1,2),(2,0)):
                A,B=q[:,a],q[:,b];sel=np.flatnonzero((A[:,1]<y)!=(B[:,1]<y))
                if not len(sel):continue
                w=(y-A[sel,1])/(B[sel,1]-A[sel,1]);out[sel,n[sel]]=A[sel][:,[0,2]]*(1-w[:,None])+B[sel][:,[0,2]]*w[:,None];n[sel]+=1
            if np.any(n!=2):raise ValueError('degenerate slice intersection')
            A=out[:,0];B=out[:,1]
            for k,z in enumerate(zq):
                h=(A[:,1]<z)!=(B[:,1]<z);a=A[h];b=B[h]
                if len(a)%2:odd.append((pi,j,k,len(a)));continue
                if not len(a):continue
                w=(z-a[:,1])/(b[:,1]-a[:,1]);xx=np.sort(a[:,0]*(1-w)+b[:,0]*w)
                occupied[:,j,k]=(np.searchsorted(xx,xs.astype(float),side='right')%2)==1
        union|=occupied
    if odd:raise ValueError(f'odd exact parity intersections: {odd[:5]} total {len(odd)}')
    return union
