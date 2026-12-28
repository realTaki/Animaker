"""Actual observation-only fit, no source geometry/depth access."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import distance_transform_edt,map_coordinates
from PIL import Image
from geometry import *
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def slug(y):return f'yp{y}_ep0'
def mask(y):return np.asarray(Image.open(ROOT/'train'/f'{slug(y)}-mask.png'))>0
def vnorm(P,F):
    t=P[F];a=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.zeros_like(P)
    for j in range(3):np.add.at(n,F[:,j],a)
    return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20)
def initial():
    bounds=[]
    for y in (0,90):
        yy,xx=np.where(mask(y));bounds.append([xx.min()+.5,xx.max()+.5,yy.min()+.5,yy.max()+.5])
    # Orthographic global location from image bbox midpoints, never source vertices.
    a,b=np.array(bounds);cx=(np.mean(a[:2])-W/2)/S+TARGET[0];cy=(np.mean(b[:2])-W/2)/S+TARGET[1];cz=(H/2-np.mean([*a[2:],*b[2:]]))/S+TARGET[2]
    dx=(a[1]-a[0])/S;dy=(b[1]-b[0])/S;dz=np.mean([a[3]-a[2],b[3]-b[2]])/S
    q=np.array([cx,cy,cz,np.hypot(dx,dy)/2,dz/2,30.,22.,0.,.20,0.,2.0,2.5,.65,.25])
    # Generic model bounds scaled by solely observed bbox, same in both arms.
    lo=np.array([cx-10,cy-10,cz-10,max(3,q[3]*.35),max(5,q[4]*.60),-70,-75,-45,-.55,-6,.4,.6,0,0])
    hi=np.array([cx+10,cy+10,cz+10,q[3]*1.40,q[4]*1.40,85,75,45,.55,6,6,8,2.5,1.5])
    scales=np.array([6,6,6,8,5,45,40,25,.30,4,3,3,1.2,1])
    return q,lo,hi,scales,bounds
def fit_mask(angles):
    q0,lo,hi,scales,bbox=initial();D=np.c_[np.cos(np.arange(72)*2*np.pi/72),np.sin(np.arange(72)*2*np.pi/72)]
    obs=[(cam(y),mask_support(mask(y),D)) for y in angles]
    calls=0
    def fun(q):
        nonlocal calls;calls+=1
        P,F=mesh(q)
        r=np.concatenate([(support(P,R,D)-s)/S for R,s in obs])/np.sqrt(72*len(obs))
        # Same weak dimensionless prior; regularizes underdetermined physical depth.
        return np.r_[r,.18*(q-q0)/scales]
    start=time.monotonic();res=least_squares(fun,q0,bounds=(lo,hi),max_nfev=180,ftol=1e-9,xtol=1e-9,gtol=1e-9,x_scale=scales)
    q=res.x;P,F=mesh(q)
    return q,dict(angles=angles,parameters=dict(zip(NAMES,q.tolist())),initial=q0.tolist(),bounds=[lo.tolist(),hi.tolist()],status=int(res.status),nfev=int(res.nfev),calls=calls,cost=float(res.cost),wallSeconds=time.monotonic()-start,observedMaskBounds=bbox)
def normal_field():
    # Derive actual geometric normals only from six nonnegative light image values.
    light=np.stack([np.asarray(Image.open(ROOT/'train'/f'yp45_ep0-light{k}.png'),float)/255 for k in range(6)],axis=-1)
    n=light[...,:3]-light[...,3:];norm=np.linalg.norm(n,axis=-1)
    n/=np.maximum(norm[...,None],1e-20);R=cam(45);return n@R,norm
def fit_relief(q0):
    R=cam(45);M=mask(45);dis=distance_transform_edt(M);field,fl=normal_field();P,F=mesh(q0);N=vnorm(P,F);p=project(P,R)
    # Only front pole/front-six rings, interior of source, front-facing at frozen B.
    def interp(a,q):
        return map_coordinates(a,np.stack([q[:,1]-.5,q[:,0]-.5]),order=1,mode='nearest')
    ids=np.arange(1+6*NTH)
    ok=(interp(dis,p[ids])>=4)&(interp(fl,p[ids])>.98)&((N[ids]@R[2])>.40)
    ids=ids[ok]
    # Avoid overclaiming true correspondence: screen-space observed normals, not hidden matched vertices.
    if len(ids)<20:return q0.copy(),dict(abstained=True,reason='insufficient observed front-facing interior samples',sampleCount=int(len(ids)))
    q=q0.copy();calls=0
    def fun(x):
        nonlocal calls;calls+=1
        Q=q.copy();Q[-2:]=x;P,F=mesh(Q);N=vnorm(P,F);p=project(P[ids],R)
        n=np.stack([interp(field[...,k],p) for k in range(3)],axis=-1)
        n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20)
        # penalize moving outside reliable source interior; actual observed frame space.
        inside=interp(dis,p);bad=np.maximum(0,3-inside)
        return np.r_[(N[ids]-n).ravel()/np.sqrt(len(ids)),bad/np.sqrt(len(ids)),.07*(x-q0[-2:])]
    lo=np.array([0.,0.]);hi=np.array([2.5,min(1.5,q0[10]+q0[11]-.2)])
    if hi[1]<=0:return q0.copy(),dict(abstained=True,reason='front/back separation bound',sampleCount=int(len(ids)))
    start=time.monotonic();res=least_squares(fun,np.clip(q0[-2:],lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=80,ftol=1e-9,xtol=1e-9,gtol=1e-9)
    Q=q.copy();Q[-2:]=res.x
    return Q,dict(abstained=False,parameters=dict(zip(NAMES,Q.tolist())),sampleCount=int(len(ids)),fixedVertexIDs=ids.tolist(),status=int(res.status),nfev=int(res.nfev),calls=calls,cost=float(res.cost),wallSeconds=time.monotonic()-start,normalObservationNormRange=[float(fl[M].min()),float(fl[M].max())])
def main():
    proto=json.load(open(ROOT/'protocol.json'));receipt=json.load(open(ROOT/'train'/'receipt.json'))
    for name,h in receipt['files'].items():
        if sha(ROOT/'train'/name)!=h:raise ValueError('train hash mismatch')
    o=ROOT/'candidate';o.mkdir(exist_ok=False)
    A,ra=fit_mask([0,90]);B,rb=fit_mask([0,90,45]);C,rc=fit_relief(B)
    for name,q,r in [('A',A,ra),('B',B,rb),('C',C,rc)]:
        P,F=mesh(q);np.savez_compressed(o/f'{name}-mesh.npz',P=P,I=F,parameters=q)
        # Input-independent editable source configuration; actual fit parameters private.
        print(name,len(P),len(F),q.round(4),r.get('cost'),r.get('calls'),flush=True)
        (o/f'{name}-fit.json').write_text(json.dumps(r,indent=2))
    files=[*sorted(o.glob('*')),ROOT/'protocol.json',ROOT/'geometry.py',ROOT/'prepare.py',ROOT/'fit.py',ROOT/'evaluate.py',ROOT/'train'/'receipt.json',ROOT/'prereg.sha256']
    fr={'scope':'candidate A/B/C joint freeze before any new held capture','files':[dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size) for p in files]}
    (ROOT/'freeze.json').write_text(json.dumps(fr,indent=2));print('FREEZE',sha(ROOT/'freeze.json'),flush=True)
if __name__=='__main__':main()
