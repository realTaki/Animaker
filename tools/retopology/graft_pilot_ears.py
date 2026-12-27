"""Stitch the ear root and cartilage into the evaluated Pilot skin, in rest
space. The unchanged scalp and original mouth/orbit controls keep their IDs.
Usage: python ... accepted-fixed.glb source-seed.json fitted-cage.json out.json
"""
import sys,json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from base.fit.graft_quad import graft
from base.fit.quad_shell import validate
from reference.pilot.calibration.rest_binding import load_head,LIFT
ref,seed,inp,out=sys.argv[1:];tri=load_head(ref);w=cKDTree(np.array(json.load(open(seed))['vertices']))
p=json.load(open(inp));form=json.load(open('reference/pilot/profile/pilot-form.json'))['ear'];c=json.load(open('reference/pilot/profile/pilot-pinna-cage.json'))
cen=np.array(form['center'])+np.array([0,LIFT,0]);outline=np.array([r[1:] for r in c['outline']]);angs=np.arctan2(outline[:,1],outline[:,0]);order=np.argsort(angs);ang=angs[order];OO=outline[order];P=PchipInterpolator(np.r_[ang-2*np.pi,ang,ang+2*np.pi],np.vstack([OO,OO,OO]),axis=0)
def side_hit(y,z):
    selected=tri[(tri[:,:,1].min(1)<=y)&(tri[:,:,1].max(1)>=y)&(tri[:,:,2].min(1)<=z)&(tri[:,:,2].max(1)>=z)]
    a=selected[:,1]-selected[:,0];b=selected[:,2]-selected[:,0];o=np.array([y,z])-selected[:,0,1:];den=a[:,1]*b[:,2]-a[:,2]*b[:,1]
    with np.errstate(divide='ignore',invalid='ignore'):u=(o[:,0]*b[:,2]-o[:,1]*b[:,1])/den;v=(a[:,1]*o[:,1]-a[:,2]*o[:,0])/den
    return (selected[:,0,0]+u*a[:,0]+v*b[:,0])[(u>=0)&(v>=0)&(u+v<=1)].max()
rows=[1.485,1.493,1.500,1.509,1.518,1.526,1.534,1.542,1.551,1.563]
def theta_point(j,y):
    t=tri[(tri[:,:,1].min(1)<=y)&(tri[:,:,1].max(1)>y)]
    pts=[]
    for i,k in ((0,1),(1,2),(2,0)):
        a,b=t[:,i],t[:,k];m=(a[:,1]>y)!=(b[:,1]>y);r=(y-a[m,1])/(b[m,1]-a[m,1]);pts.extend((a[m]+r[:,None]*(b[m]-a[m]))[:,[0,2]])
    pts=np.array(pts);zc=.5*(pts[:,1].min()+pts[:,1].max());theta=2*np.pi*(j/48-.5)
    rr=np.interp(theta,np.arctan2(pts[:,0],pts[:,1]-zc),np.hypot(pts[:,0],pts[:,1]-zc),period=2*np.pi)
    d,idx=w.query([rr*np.sin(theta),y,zc+rr*np.cos(theta)]);assert d<.00015,(j,y,d);return int(idx)
def relief(u,v):
    k=0
    for r in c['ridges']:
        a=np.array(r['path'][:-1]);vec=np.diff(np.array(r['path']),axis=0);p=np.array([u,v])-a;t=np.clip((p*vec).sum(1)/(vec**2).sum(1),0,1);d=np.linalg.norm(p-t[:,None]*vec,axis=1).min()
        k=max(k,(r['liftMm']*(.55 if r is c['ridges'][-1] else 1))*np.exp(-.75*(d/r['radius'])**2))
    cu=c['cup'];return k-cu['recessMm']*np.exp(-1.4*np.sum(((np.array([u,v])-cu['center'])/cu['radii'])**2))
for sign,j0,j1 in ((1,33,41),(-1,7,15)):
    grid={(j,k):theta_point(j,y) for j in range(j0,j1+1) for k,y in enumerate(rows)};N=len(rows)-1
    order=[(j,0) for j in range(j0,j1)]+[(j1,k) for k in range(N)]+[(j,N) for j in range(j1,j0,-1)]+[(j0,k) for k in range(N,0,-1)]
    bounds=[grid[a] for a in order];index={frozenset(f):i for i,f in enumerate(p['faces'])}
    remove=[index[frozenset([grid[j,k],grid[j+1,k],grid[j+1,k+1],grid[j,k+1]])] for j in range(j0,j1) for k in range(N)]
    # Sinus to root, posterior bridge, helix rim, scapha and conchal floor.
    layers=[('skin',1.27,0,.62),('root',1.115,0,1),('rear',1.065,.55,1),('rim',1.00,3.7,1),('helix',.87,6.7,1),('scapha',.68,2.1,1),('ramus',.53,3.3,1),('crura',.40,2.6,1),('concha',.28,1.4,1),('floor',.13,1.0,1)]
    rings=[];C=np.array(c['centre']);count=len(bounds)
    for name,r,dep,blend in layers:
        rr=[]
        for n,(j,k) in enumerate(order):
            th=np.arctan2(2*k/N-1,2*(j-j0)/(j1-j0)-1);op=P(np.arctan2(np.sin(th),-sign*np.cos(th)));u,v=C+r*(op[:2]-C)
            theta=np.arctan2(np.sin(th),-sign*np.cos(th))
            # A circular conchal floor cannot inherit the exterior tragal notch:
            # its concavity would collapse one coarse closing quad.
            sm=np.clip((.42-r)/.29,0,1)
            disk=C+r*np.array([.78*np.cos(theta),.96*np.sin(theta)])
            u,v=(1-sm)*np.array([u,v])+sm*disk
            dy=v*form['height'];dz=u*form['width']-form['lean']*dy;y=cen[1]+dy;z=cen[2]+dz
            sculpt=relief(u,v) if name in ('scapha','ramus','crura','concha','floor') else 0.
            x=cen[0]-form['flare']*dz+form['tilt']*dy+.001*(dep+op[2]*r+sculpt)
            if name in ('skin','root'):x=side_hit(y,z)-(.001 if name=='root' else 0)
            if name not in ('skin','root'):
                # Anchor the projecting cartilage above its own local cranial envelope.
                # A raw absolute x can land *behind* the root at the anterior hinge.
                protr=max(.001,x-side_hit(y,z));base=side_hit(y,z)
                x=base+({'rear':.0017,'rim':.0042,'helix':.0051,'scapha':.0025,'ramus':.0029,'crura':.0026,'concha':.0013,'floor':.0013}[name])
                x+=({'rear':.14,'rim':.29,'helix':.33,'scapha':.51,'ramus':.66,'crura':.71,'concha':.62,'floor':.43}[name])*protr
            target=np.array([sign*x,y,z]);a=np.array(p['vertices'][bounds[n]]);rr.append((a*(1-blend)+target*blend).tolist())
        rings.append(rr)
    # The transition runs strictly from the original outer opening to the
    # root, not past the opening at the low lobule/mandible junction.
    bridge=.53*np.array(p['vertices'])[bounds]+.47*np.asarray(rings[1])
    for b in bridge:b[0]=sign*side_hit(b[1],b[2])
    rings[0]=bridge.tolist()
    floor=np.mean(rings[-1],axis=0);p=graft(p,remove,bounds,rings,floor,'Auricle.'+('L' if sign>0 else 'R'))
p['anatomicalRevision']='whole-head + shared-index auricular roots, helix, scapha, crura and concha on both sides';Path(out).write_text(json.dumps(p,separators=(',',':'))+'\n');print(validate(p))
