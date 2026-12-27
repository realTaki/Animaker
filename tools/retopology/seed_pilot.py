"""Bootstrap an editable neutral quad control mesh from the accepted Pilot head.
Run once, not at runtime: the JSON *is* the new artist-editable model.
R88 is used as a silhouette witness; essential eye and mouth loops are authored
from the current profile. Ears remain separate editable local cages."""
import sys,json,functools,math,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from base.fit.quad_shell import shell,validate
from reference.pilot.calibration.rest_binding import load_head,LIFT
p=argparse.ArgumentParser();p.add_argument('reference_glb');p.add_argument('output');a=p.parse_args()
tri=load_head(a.reference_glb)
y0=float(tri[:,:,1].min());y1=float(tri[:,:,1].max())
@functools.lru_cache(maxsize=32768)
def section(y):
    s=tri[:,:,1];picked=tri[(s.min(1)<=y)&(s.max(1)>y)]
    seg=[]
    for i,j in ((0,1),(1,2),(2,0)):
        A=picked[:,i,:];B=picked[:,j,:];good=(A[:,1]>y)!=(B[:,1]>y);t=(y-A[good,1])/(B[good,1]-A[good,1])
        hit=A[good]+t[:,None]*(B[good]-A[good]);seg.extend(hit[:,[0,2]].tolist())
    q=np.array(seg);zc=float((max(q[:,1])+min(q[:,1]))/2)
    theta=np.arctan2(q[:,0],q[:,1]-zc);r=np.hypot(q[:,0],q[:,1]-zc);k=np.argsort(theta)
    return theta[k],r[k],zc
def surface(u,y):
    th,r,zc=section(round(y,7));rad=np.interp(u,th,r,period=2*np.pi)
    return np.array([math.sin(u)*rad,y,zc+math.cos(u)*rad])
# Barycentrically intersect the *actual* authoring surface on +Z at given x,y.
lo=tri[:,:,:2].min(1);hi=tri[:,:,:2].max(1)
def front(x,y):
    t=tri[(lo[:,0]<=x)&(hi[:,0]>=x)&(lo[:,1]<=y)&(hi[:,1]>=y)];u=t[:,1]-t[:,0];v=t[:,2]-t[:,0];w=np.array([x,y])-t[:,0,:2];d=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    ok=abs(d)>1e-12;d=d[ok];t=t[ok];u=u[ok];v=v[ok];w=w[ok]
    b=(w[:,0]*v[:,1]-w[:,1]*v[:,0])/d;c=(u[:,0]*w[:,1]-u[:,1]*w[:,0])/d;z=t[:,0,2]+b*u[:,2]+c*v[:,2]
    q=z[(b>=-1e-6)&(c>=-1e-6)&(b+c<=1+1e-6)];return float(q.max()) if len(q) else float('nan')
profile=json.loads(Path('reference/pilot/profile/pilot-fixed-orbit.json').read_text())['aperture'];ink=json.loads(Path('reference/pilot/profile/pilot-lid-drawing.json').read_text())['front']
N=48;rows=[y0+.0014,1.448,1.454,1.460,1.465,1.470,1.474,1.479,1.485,1.493,1.500,1.509,1.518,1.526,1.534,1.542,1.551,1.563,1.577,1.591,1.606,1.620,1.632,1.642,1.649,y1-.0018]
def skin_bridge(outer,x,y,w):
    # The tangent of a skull approaching the temple becomes vertical in a front
    # XY chart. Travel by angle/height on the common skin chart, not by the
    # projected X coordinate; otherwise one cell can travel >30 mm in Z.
    z=front(x,y);th=math.atan2(x,z-section(round(y,7))[2])
    u0=math.atan2(outer[0],outer[2]-section(round(outer[1],7))[2])
    return surface(u0+(th-u0)*w,(1-w)*outer[1]+w*y)
ports=[]
for side,name,j0,j1 in [(1,'Orbit.L',25,33),(-1,'Orbit.R',15,23)]:
    def eye(theta,station,outer,side=side):
        end=profile['temporal'];beg=profile['nasal'];t=(1+side*math.cos(theta))*.5
        line=np.array(ink['upper' if math.sin(theta)>0 else 'lower']);y=LIFT+profile['floor']+(profile['ceiling']-profile['floor'])*np.interp(t,line[:,0],line[:,1])
        x=side*(beg+(end-beg)*t);m,d,shrink=station
        if 0<m<1:
            p=skin_bridge(outer,x,y,m);p[2]-=d;return p
        if shrink: x=side*(beg+end)/2+(x-side*(beg+end)/2)*(1-shrink);y=(profile['irisY']+LIFT)+(y-(profile['irisY']+LIFT))*(1-shrink)
        return [x,y,front(x,y)-d]
    ports.append(dict(name=name,cell_rect=(j0,j1,10,16),layers=[(.40,0,0),(.74,-.00045,0),(1,0,0),(1,.0019,.025),(1,.006,.13),(1,.009,.25)],point=eye,floor=lambda rr:rr.mean(0)))
def mouth(theta,station,outer):
    m,d,h=station;t=math.cos(theta);x=t*.0109;mid=1.4345+LIFT-.00101*t*t;y=mid+math.sin(theta)*h*(1-.25*t*t)
    if m<1:
        p=skin_bridge(outer,x,y,m);p[2]-=d;return p
    return [x,y,front(x,y)-d]
ports.append(dict(name='Oral.seam',cell_rect=(21,27,3,8),layers=[(.45,0,.0032),(.76,-.00030,.0018),(.94,-.0002,.0011),(1,0,.00031),(1,.0012,.00028),(1,.0034,.00021)],point=mouth,floor=lambda rr:rr.mean(0)))
def nasal(theta,station,outer):
    # Anatomical shape, not an aperture. Bridge rails and alar support ring
    # converge to ordinary quads at the nose tip.
    a,w,h=station;x=w*math.cos(theta);y=1.498+h*math.sin(theta)
    return skin_bridge(outer,x,y,a)
ports.append(dict(name='Nasal.tip',cell_rect=(23,25,8,13),layers=[(.5,.006,.009),(.84,.005,.006),(1,.0029,.0032)],point=nasal,
    floor=lambda rr:np.array([0.,1.498,front(0.,1.498)])))
poles=[tri.reshape(-1,3)[tri.reshape(-1,3)[:,1].argmin()].tolist(),tri.reshape(-1,3)[tri.reshape(-1,3)[:,1].argmax()].tolist()]
c=shell(rows,N,surface,ports,poles);c['format']='Animaker.quad-cage/v1';c['units']='m';c['basis']='rest Y up, +Z face';c['generator']='seed_pilot as a one-time transfer; edit these rest vertices directly'
metrics=validate(c);print(metrics)
if any(metrics[k] for k in ['nonmanifoldEdges','misorientedSharedEdges','boundaryEdges']) or metrics['euler']!=2:raise ValueError('control mesh invalid')
Path(a.output).write_text(json.dumps(c,separators=(',',':'))+'\n')
