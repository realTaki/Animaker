"""Original Willow segmented groom from actual video observations.
All hair authored independently; reference-derived group organization, no imported game hair.
World metres, +Y up/+Z front, actual FB7 head is read only.
"""
from pathlib import Path
import json,hashlib,math,os
from functools import lru_cache
import numpy as np
from scipy.interpolate import CubicHermiteSpline,PchipInterpolator
P=Path(__file__).resolve().parent.parent
HEAD=Path(os.environ['WILLOW_HEAD_MESH'])
head=json.loads(HEAD.read_text()); skin=head[0]; V=np.asarray(skin['P']); F=np.asarray(skin['F']); TRI=V[F]; O=np.array([0.,1.637,0.])
E1=TRI[:,1]-TRI[:,0]; E2=TRI[:,2]-TRI[:,0]; T0=O-TRI[:,0]
U=np.array([-1,-.75,-.45,0,.45,.75,1,.75,.45,0,-.45,-.75])
UP=np.arange(12)<=6
def unit(a):
 n=np.linalg.norm(a);return a/max(n,1e-12)
def scalp_direction(theta,az):
 th=np.deg2rad(theta);a=np.deg2rad(az);q=np.array([np.sin(th)*np.sin(a),np.cos(th),np.sin(th)*np.cos(a)])
 w=np.clip(theta/76.,0.,1.); tilt=np.deg2rad(25.*(1-w*w*(3-2*w)))
 c=np.cos(tilt);s=np.sin(tilt);return np.array([q[0],q[1]*c-q[2]*s,q[1]*s+q[2]*c])
def ray_skin(theta,az):
 q=scalp_direction(theta,az)
 h=np.cross(np.broadcast_to(q,E2.shape),E2);det=np.sum(E1*h,1);valid=abs(det)>1e-12;inv=np.divide(1.,det,out=np.zeros_like(det),where=valid)
 u=inv*np.sum(T0*h,1);Q=np.cross(T0,E1);v=inv*(Q@q);t=inv*np.sum(E2*Q,1)
 hit=valid&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)&(t>0)
 if not hit.any():raise ValueError(f'No real scalp ray {theta} {az}')
 return O+q*t[hit].max(),q
def smooth(a,b,x):
 t=np.clip((x-a)/(b-a),0,1);return float(t*t*(3-2*t))
def ramp(x):return max(0,1-x*x)
def shades(family,u,progress,front,which):
 # Fixed per-surface pigment, no camera input. Warm edge/root, pale central planes,
 # slightly darker inner leaves. Strong dark line only a narrow natural overlap edge.
 base=np.array([.985,.908,.768]) if family!='inner' else np.array([.945,.847,.697])
 variance=[-.012,.008,.0,.014,-.008][which%5];edge=(abs(u)**5)
 root=.020*(1-smooth(.04,.22,progress))
 lower=.016*smooth(.78,1,progress)
 pigment=base+variance-np.array([.037,.048,.050])*edge-root-lower
 hi=.065*np.exp(-((progress-.28)/.095)**2)*np.exp(-((u+.10)/.49)**2)
 pigment+=np.array([1.,1.05,1.5])*hi
 if not front:pigment-=np.array([.045,.057,.068])
 return np.clip(pigment,0,1)
def crown_row(theta,ac,hw,collapse=0.,depth=.009,camber=.007,tip_theta_bias=0,lift_bias=0.):
 row=[]
 for u,front in zip(U,UP):
  th=theta+tip_theta_bias*u*(1-collapse)
  # Continuous shared global root flow maps every sector boundary identically.
  a=ac+hw*u; g=smooth(0,75,theta);aa=a+g*(12+8*np.sin(np.deg2rad(a+25)))
  th += 4.0*np.sin(np.deg2rad(a-20))*np.sin(np.pi*min(theta,100)/100)
  q,d=ray_skin(th,aa)
  # Exact common scalp edge at all shared upper angular partition boundaries.
  # Thin geodesic crescents, broad ridge, no additional global scalp mesh.
  w=ramp(u)
  fade=.20+.80*smooth(38,92,theta)
  bump=fade*(camber*w**1.4+(depth*w**.8 if front else .0004*w))
  # Thin common seam edge standoff, outer leaves naturally rise into a broad ridge.
  off=.0075+lift_bias*smooth(62,95,theta)+bump*max(0.25,1-collapse)
  row.append(q+d*off)
 return np.asarray(row)
def ring_free(c,s,n,w,camber,thick):
 out=[]
 for u,front in zip(U,UP):
  arc=ramp(u)
  dep=camber*arc**1.15+(thick*arc**.73 if front else -thick*.22*arc)
  out.append(c+s*w*u+n*dep)
 return np.asarray(out)
def ring_centroid(r):return (r[3]+r[9])/2
def free_rows(start,join_ring,knots,s_hint,n_pref,steps,root=False,first_deriv=None,flat=False,z_level=None):
 # knots contain xyz, half-width, camber, thickness. First knot is an exact
 # physical root or the true Crown/free interface, not an independently pasted primitive.
 K=np.array(knots,float,copy=True);pts=K[:,:3];pts[0]=start
 if (pts[-1,1]>pts[-2,1]) and abs(pts[0,1]-pts[-1,1])>.15:
  pts[-1,1]=pts[-2,1]-.004
 # One shared posterior sweep depth by height, separately placed layers
 # prevent crossing when adjacent wide clumps overlap in the rear projection.
 fy=np.array([1.08,1.14,1.20,1.27,1.34,1.42,1.52,1.62,1.72])
 fz=np.array([-.202,-.219,-.228,-.237,-.218,-.191,-.156,-.128,-.092])
 zfield=PchipInterpolator(fy,fz,extrapolate=True)
 if z_level is not None:
  for k in range(1,len(pts)):
   blend=smooth(1.59,1.43,pts[k,1]);pts[k,2]=(1-blend)*pts[k,2]+blend*(float(zfield(pts[k,1]))+z_level)
 l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))];l/=l[-1]
 deriv=np.empty_like(pts);deriv[0]=(pts[1]-pts[0])/(l[1]-l[0]);deriv[-1]=(pts[-1]-pts[-2])/(l[-1]-l[-2])
 for i in range(1,len(pts)-1):deriv[i]=(pts[i+1]-pts[i-1])/(l[i+1]-l[i-1])
 if first_deriv is not None:deriv[0]=unit(first_deriv)*np.linalg.norm(deriv[0])*.94
 cfun=CubicHermiteSpline(l,pts,deriv,axis=0);props=PchipInterpolator(l,K[:,3:],axis=0)
 ycurve=PchipInterpolator(l,pts[:,1]) if (np.diff(pts[:,1])<=1e-9).all() else None
 # Exact join frame transported; stable preferred normal gradually follows free curls.
 t0=unit(cfun(0,1));s=unit(s_hint-t0*np.dot(s_hint,t0));n=unit(np.cross(t0,s))
 if np.dot(n,n_pref)<0:s=-s;n=-n
 jr=None
 if join_ring is not None:
  j=join_ring-ring_centroid(join_ring)
  jr=np.c_[j@s,j@n,j@t0]
 rows=[];frames=[]
 for j in range(1,steps):
  t=j/steps;c=cfun(t)
  if ycurve is not None:c[1]=ycurve(t)
  if z_level is not None:
   blend=smooth(1.59,1.43,c[1]);c[2]=(1-blend)*c[2]+blend*(float(zfield(c[1]))+z_level)
  vel=cfun(t,1)
  if ycurve is not None:vel[1]=ycurve(t,1)
  tang=unit(vel);sp=unit(s-tang*np.dot(s,tang))
  pref=unit(n_pref-tang*np.dot(n_pref,tang));tar=unit(np.cross(pref,tang))
  if np.dot(tar,sp)<0:tar=-tar
  # rotation-minimizing transport, small outward-directed correction to avoid underflips.
  alpha=.20 if t>.12 else .10
  s=unit((1-alpha)*sp+alpha*tar);n=unit(np.cross(tang,s))
  if flat:
   # Rear drape sections settle into a fixed nearly horizontal width direction.
   # This intentionally avoids the inner-rail folding caused by using a full
   # perpendicular frame on a broad strip at tight S bends.
   out_pref=unit(np.array([n_pref[0]*.78,0.,n_pref[2]])) if z_level is not None and abs(n_pref[0])>.45 else (np.array([0.,0.,-1.]) if z_level is not None else unit(np.array([n_pref[0]*.30,0.,n_pref[2]])))
   horiz=unit(np.cross(out_pref,np.array([0.,-1.,0.])))
   if np.dot(horiz,s)<0:horiz=-horiz
   blend=smooth(0,.34,t) if join_ring is not None else 1.
   s=unit((1-blend)*s+blend*horiz)
   n=unit((1-blend)*n+blend*unit(out_pref-s*np.dot(out_pref,s)))
  w,ca,th=props(t)
  if z_level is not None:
   # True bowed crescent depth envelope, not thick cylindrical tubes. Both
   # thin walls follow a curved arch with small differential thickness.
   ca=max(ca,.51*w*(smooth(0,.30,t) if join_ring is not None else 1.))
  radius=np.linalg.norm(cfun(t,1))**3/max(np.linalg.norm(np.cross(cfun(t,1),cfun(t,2))),1e-12)
  if not flat or t>.87:
   w=min(w,max(.0004,.72*radius))
  r=ring_free(c,s,n,max(.00005,w),max(0.,ca),max(.00008,th))
  if jr is not None and t<.24:
   old=c+np.outer(jr[:,0],s)+np.outer(jr[:,1],n)+np.outer(jr[:,2],tang)
   a=smooth(0,.24,t);r=(1-a)*old+a*r
  rows.append(r);frames.append({'t':t,'center':c.tolist(),'halfwidth_m':float(w)})
 return rows,pts[-1],frames
meshes=[];author=[]
def emit(name,family,root,rows,tip,details):
 V=np.vstack([root,np.asarray(rows).reshape(-1,3),tip]);nv=12;F=[]
 for j in range(nv):F.append([0,1+(j+1)%nv,1+j])
 for i in range(len(rows)-1):
  a=1+i*nv;b=a+nv
  for j in range(nv):
   k=(j+1)%nv
   F.extend([[a+j,a+k,b+j],[a+k,b+k,b+j]])
 a=1+(len(rows)-1)*nv
 for j in range(nv):F.append([a+j,a+(j+1)%nv,len(V)-1])
 F=np.asarray(F,int)
 vol=np.einsum('ij,ij->i',V[F[:,0]],np.cross(V[F[:,1]],V[F[:,2]])).sum()/6
 if vol<0:F=F[:,::-1].copy()
 area=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)*.5
 if (area<1e-12).any():raise ValueError(f'{name} degenerate {area.min()}')
 colors=[shades(family,0,0,True,len(meshes))]
 for i,r in enumerate(rows):
  t=(i+1)/(len(rows)+1)
  colors.extend(shades(family,u,t,fr,len(meshes))for u,fr in zip(U,UP))
 colors.append(shades(family,0,1,True,len(meshes)))
 uv=[[.5,0.]]
 for i in range(len(rows)):
  uv.extend([[float((u+1)/2),float((i+1)/(len(rows)+1))] for u in U])
 uv.append([.5,1.])
 meshes.append({'name':name,'family':family,'P':V.tolist(),'F':F.tolist(),'C':np.asarray(colors).tolist(),'UV':uv,'root':list(root),'tip':list(tip),'rings':len(rows),'around':nv,'closed':True})
 author.append({'name':name,'family':family,'V':len(V),'T':len(F),'tip_m':list(tip),'root_m':list(root),**details})
# Actual source-traced entire blade rails, not a short XY patch sewn to an
# arbitrary geodesic collar. Y is the common monotone source chart; the
# smooth clearance envelope produces an actual coherent 3D depth at every
# section. No raw face-aperture ray discontinuities.
from scipy.spatial import ConvexHull
HULL=ConvexHull(V[V[:,1]>1.47]);HEQ=HULL.equations;XH=ConvexHull(V[V[:,1]>1.47,:2])
source_scale=.292*374/(.46*450);source_shift=np.array([-2.331265700483101,22.129798792152656]);proj_scale=374/.46
# Central innovation: twelve individual semantic clumps share actual
# cross-sectional boundaries at the crown; each later separates into its
# own source-derived feather. No visible or hidden global cap object.
# Common station Y makes adjacent upper edges bit-identical, despite unequal
# sector widths and asymmetric flow. The root remains separate from ahoge.
CROWN_Y=[1.785,1.781,1.775,1.767,1.757,1.745,1.733,1.721,1.709,1.697,1.685]
CROWN_ROOT=np.array([0.,1.789,0.])
SECT={'B1 left broad outer bang':(-68,-44),'B2 left sweep':(-44,-15),'B3 center swept feather':(-15,15),'B4 right central feather':(15,42),'B5 right outer bang':(42,68),
'P1 right broad profile feather':(68,107),'P2 left broad profile feather':(-107,-68),
'R1 right outer wave':(107,137),'R2 right flowing blade':(137,166),'R3 broad central S':(166,194),'R4 left flowing blade':(194,223),'R5 left outer wave':(223,253)}
# Source front internal seam positions, manually observed on actual f239.
# Their shared angular interpolation steers crown flow without violating coverage.
FRONT_SEAMS={-44:[[225,77],[202,120],[177,171],[154,227]],-15:[[260,72],[235,130],[232,178],[234,209]],15:[[281,75],[270,129],[269,183],[285,244]],42:[[305,86],[347,139],[376,196],[408,255]]}
def physical_boundary_x(y,a):
 # Exact forward map of the shared seam surface (zero cross-section arch).
 # Invert this rather than an approximate spherical x/radius approximation.
 q=(y-1.637)/.149;amp=np.sqrt(max(.0004,1-q*q));ang=smooth(1.786,1.685,y);a+=9*np.sin(np.pi*ang)*np.sin(np.deg2rad(a+32))+8*ang
 rad=np.deg2rad(a);d=np.array([np.sin(rad),0.,np.cos(rad)]);origin=np.array([0.,y,0.]);aa=HEQ[:,:3];base=aa@origin+HEQ[:,3]
 ell=amp/np.sqrt((d[0]/.123)**2+(d[2]/.130)**2);den=aa@d;ok=den>1e-10;rr=np.min(-base[ok]/den[ok]);r=.5*(ell+rr+np.sqrt((ell-rr)**2+.002**2)) if rr>0 and np.all(base<=1e-6)else ell
 return d[0]*(r+.0038*amp)
@lru_cache(maxsize=256)
def boundary_angles(y):
 keys=[-107,-68,-44,-15,15,42,68,107,137,166,194,223,253];vals={k:float(k)for k in keys}
 sy=((1.612-y)*proj_scale+374/2-source_shift[1])/source_scale
 g=.92*smooth(1.786,1.735,y)
 for k,pts in FRONT_SEAMS.items():
  p=np.asarray(pts);xx=np.interp(sy,p[:,1],p[:,0]);x=((xx*source_scale+source_shift[0])-295/2)/proj_scale
  lo,hi=-68.,68.
  for _ in range(24):
   mid=(lo+hi)*.5
   if physical_boundary_x(y,mid)<x:lo=mid
   else:hi=mid
  vals[k]=(1-g)*k+g*(lo+hi)*.5
 front=[-68,-44,-15,15,42,68]
 for i in range(1,len(front)-1):vals[front[i]]=max(vals[front[i-1]]+4.,min(vals[front[i]],68.-4*(len(front)-1-i)))
 return vals
def common_crown_row(y,name):
 k0,k1=SECT[name];bounds=boundary_angles(y);a0,a1=bounds[k0],bounds[k1];q=(y-1.637)/.149;amp=np.sqrt(max(.0004,1-q*q));aa=HEQ[:,:3];bb=HEQ[:,3];origin=np.array([0.,y,0.]);base=aa@origin+bb
 row=[]
 for u,front in zip(U,UP):
   a=a0+(a1-a0)*(u+1)/2
   # The source's broad diagonal part occurs toward the front. A smooth shared
   # angular warp introduces directional flow without separating neighbors.
   t=smooth(1.786,1.685,y);a+=9*np.sin(np.pi*t)*np.sin(np.deg2rad(a+32))+8*t
   rad=np.deg2rad(a);d=np.array([np.sin(rad),0.,np.cos(rad)])
   ell=amp/np.sqrt((d[0]/.123)**2+(d[2]/.130)**2)
   den=aa@d;ok=den>1e-10
   rr=np.min(-base[ok]/den[ok])
   if rr>0 and np.all(base<=1e-6):r=.5*(ell+rr+np.sqrt((ell-rr)**2+.002**2))
   else:r=ell
   arch=ramp(u)
   off=.0038*amp+(.0015*arch**1.4 if front else -.0002*arch)*amp
   row.append(origin+d*(r+off))
 return np.asarray(row)
def hybrid_rows(name,tip_y,lower_func,stations):
 assert tip_y< CROWN_Y[-1]
 ys=CROWN_Y+np.linspace(CROWN_Y[-1],tip_y,stations)[1:-1].tolist();rows=[]
 for y in ys:
   mu=smooth(1.720,1.665,y) if name.startswith(('B2','B3','B4')) else smooth(1.678,1.594,y)
   if mu==0.:r=common_crown_row(y,name)
   elif mu==1.:r=lower_func(y)
   else:r=(1-mu)*common_crown_row(y,name)+mu*lower_func(y)
   rows.append(r)
 return rows
def source_xy(p):
 x,y=np.asarray(p)*source_scale+source_shift
 return np.array([(x-295/2)/proj_scale,1.612+(374/2-y)/proj_scale])
def coherent_front_z(x,y):
 # Smooth head-shaped clearance measured from actual FB7 width/depth/crown.
 # Hull clearance is evaluated only for a feasible XY ray; never emitted as cap.
 t=(y-1.637)/.146
 amp=np.sqrt(max(.001,1-t*t));rx=.123*amp+.003
 # A smoothly declining lateral depth prevents hard shelves at projected silhouette.
 ratio=x/rx
 ss=np.sqrt(.5*((1-ratio*ratio)+np.sqrt((1-ratio*ratio)**2+.035**2)))
 analytic=.003+.128*amp*ss
 aa=HEQ[:,:3];bb=HEQ[:,3];rest=aa[:,0]*x+aa[:,1]*y+bb
 pos=aa[:,2]>1e-9;neg=aa[:,2]<-1e-9
 hi=np.min(-rest[pos]/aa[pos,2]);lo=np.max(-rest[neg]/aa[neg,2]);inside=(hi>=lo and (rest[np.abs(aa[:,2])<=1e-9]<=1e-7).all())
 if inside:
   # 3mm smooth max, rather than jumping to a rear-facing skin triangle when
   # an actual eye aperture is visible. This is only clearance geometry.
   return .5*(analytic+hi+np.sqrt((analytic-hi)**2+.004**2))
 # Externally a thin lock can extend outside the head XY outline. Avoid a depth
 # discontinuity at the lateral edge with a nonzero smooth side depth.
 return max(analytic,.018)
def side_surface_x(y,z,sign):
 aa=HEQ[:,:3];bb=HEQ[:,3];rest=aa[:,1]*y+aa[:,2]*z+bb;dn=sign*aa[:,0];pos=dn>1e-9;neg=dn<-1e-9
 hi=np.min(-rest[pos]/dn[pos]);lo=np.max(-rest[neg]/dn[neg]);ok=hi>=lo and (rest[np.abs(dn)<=1e-9]<=1e-7).all()
 d=(y-1.637)/.146;amp=np.sqrt(max(.001,1-d*d));r=z/(.128*amp+.003);ana=.003+.123*amp*np.sqrt(.5*((1-r*r)+np.sqrt((1-r*r)**2+.035**2)))
 return max(ana,hi) if ok else max(ana,.014)
def outer_bang_depth(y,sign):
 ys=[1.57,1.59,1.61,1.63,1.65,1.68]
 return float(np.interp(y,ys,[.062,.060,.062,.076,.098,.118] if sign>0 else [.068,.066,.069,.082,.101,.118]))
def outer_bang_ring(name,y,row,width):
 if not name.startswith(('B1','B5')):return row
 sign=-1 if name.startswith('B1')else 1;blend=smooth(1.674,1.624,y);zc=outer_bang_depth(y,sign)
 # Genuine swept angular crescent along the side of the head. All vertices
 # in a single section share the same continuous depth rail and differ by
 # width and thickness; no per-vertex clamping can collapse/fold the strip.
 half=min(.026,.53*width);out=[]
 for u,front in zip(U,UP):
  arch=ramp(u);z=zc-sign*u*half
  d=side_surface_x(y,z,sign)+.004+min(.005,width*.11)*arch**1.2
  d+=min(.0028,width*.09)*arch**.8 if front else -.0003*arch
  out.append([sign*d,y,z])
 section=(1-blend)*row+blend*np.asarray(out)
 # Source f239 broad outer forelocks have two gentle curved flow ridges, not
 # a uniformly flat sheet. Raise the original outer skin by a small bounded
 # crescent relief (same topology, no new separate floating sliver).
 for j,(u,fr) in enumerate(zip(U,UP)):
  if not fr:continue
  arch=ramp(u);rad=unit(np.array([section[j,0],0.,section[j,2]]));gain=smooth(1.683,1.642,y);det=.0020*min(1.,width/.03)*gain*arch*(np.exp(-((u+.43)/.29)**2)+np.exp(-((u-.40)/.29)**2));section[j]+=rad*det
 return section
def outer_bang_tip(name,x,y,z):
 if not name.startswith(('B1','B5')):return np.asarray([x,y,z])
 sign=-1 if name.startswith('B1')else 1;zc=outer_bang_depth(y,sign)
 return np.asarray([sign*(side_surface_x(y,zc,sign)+.004),y,zc])
def source_bang(name,left,right,layer):
 left=np.asarray(left,float);right=np.asarray(right,float)
 assert np.all(np.diff(left[:,1])>0) and np.all(np.diff(right[:,1])>0) and np.array_equal(left[0],right[0]) and np.array_equal(left[-1],right[-1])
 l=PchipInterpolator(left[:,1],left[:,0]);r=PchipInterpolator(right[:,1],right[:,0]);pt=source_xy(left[-1])
 def lower(y):
   sy=np.clip(((1.612-y)*proj_scale+374/2-source_shift[1])/source_scale,left[0,1]+.05,left[-1,1]-.001)
   t=(sy-left[0,1])/(left[-1,1]-left[0,1]);xl=float(l(sy));xr=float(r(sy))
   extra=3*smooth(0,.13,t)*(1-smooth(.55,.85,t));xl-=extra;xr+=extra
   # The actual f239 thin swept secondary fringe tapers before its apex;
   # narrow the late cross-section along the traced asymmetric path.
   if name.startswith(('B2','B3','B4')):
    mid=(xl+xr)/2;scale=1-.18*smooth(.58,.94,t);xl=mid+(xl-mid)*scale;xr=mid+(xr-mid)*scale
   width=(xr-xl)*source_scale/proj_scale;row=[]
   for u,front in zip(U,UP):
    x,_=source_xy([xl+(xr-xl)*(u+1)/2,sy]);arch=ramp(u);z=coherent_front_z(x,y)+.0055+layer
    z+=min(.0028,width*.06)*arch**.78 if front else -.00035*arch;z+=.0018*arch*min(1.,width/.035)
    row.append([x,y,z])
   return outer_bang_ring(name,y,np.asarray(row),width)
 rows=hybrid_rows(name,pt[1],lower,18);tip=outer_bang_tip(name,pt[0],pt[1],coherent_front_z(*pt)+.0055+layer)
 emit(name,'bangs',CROWN_ROOT,rows,tip,{'source_left_rail_px':left.tolist(),'source_right_rail_px':right.tolist(),'coupled_crown_y_m':CROWN_Y,'sector_deg':SECT[name],'layer_m':layer,'source':'Actual f239 lower blade contours + shared physical crown partition'})
# Each pair consists of deliberate observed outer and inner boundary curves.
# Adjacent pairs are layered and asymmetrically swept; tips differ in length.
source_bang('B1 left broad outer bang',
 [[257,70],[187,83],[135,131],[99,192],[84,250],[93,311],[124,353],[158,374]],
 [[257,70],[231,91],[195,141],[155,207],[133,266],[134,318],[146,350],[158,374]],.001)
source_bang('B2 left sweep',
 [[264,70],[231,81],[211,120],[187,166],[164,212],[149,246],[156,264]],
 [[264,70],[257,102],[230,143],[211,181],[180,221],[160,249],[156,264]],.007)
source_bang('B3 center swept feather',
 [[275,69],[254,101],[233,153],[234,194],[250,237],[276,277],[303,295]],
 [[275,69],[286,92],[274,143],[269,187],[278,237],[291,277],[303,295]],.010)
source_bang('B4 right central feather',
 [[281,71],[297,105],[306,157],[319,207],[350,251],[374,284]],
 [[281,71],[320,103],[344,152],[367,205],[382,248],[374,284]],.008)
source_bang('B5 right outer bang',
 [[291,74],[329,111],[372,169],[401,232],[414,286],[413,323],[405,359]],
 [[291,74],[343,96],[401,145],[438,208],[453,265],[440,319],[405,359]],.0015)
# Actual positive/negative profile temporal perimeter rails. These are broad
# anatomically curved individual side locks, not a backing shell. We use
# direct observations from f319 and f419, separately, because the AI source
# has visibly different temporal details in each direction.
def side_yz(p,sign):
 shift=np.array([-2.3387713136286763,24.767673188287944] if sign>0 else [6.117437980295335,31.62614661823963])
 sx,sy=np.asarray(p)*source_scale+shift
 return np.array([1.612+(374/2-sy)/proj_scale,-sign*(sx-295/2)/proj_scale])
def lateral_clearance(y,z,sign):
 d=(y-1.637)/.146;amp=np.sqrt(max(.001,1-d*d));rz=.128*amp+.003
 ratio=z/rz;ss=np.sqrt(.5*((1-ratio*ratio)+np.sqrt((1-ratio*ratio)**2+.035**2)))
 analytic=.003+.123*amp*ss
 aa=HEQ[:,:3];bb=HEQ[:,3];rest=aa[:,1]*y+aa[:,2]*z+bb;den=sign*aa[:,0]
 pos=den>1e-9;neg=den<-1e-9;hi=np.min(-rest[pos]/den[pos]);lo=np.max(-rest[neg]/den[neg])
 inside=(hi>=lo and (rest[np.abs(den)<=1e-9]<=1e-7).all())
 if inside:return .5*(analytic+hi+np.sqrt((analytic-hi)**2+.004**2))
 return max(analytic,.014)
def profile_clump(name,sign,left,right,layer):
 left=np.asarray(left,float);right=np.asarray(right,float);assert np.array_equal(left[0],right[0])and np.array_equal(left[-1],right[-1])
 assert (np.diff(left[:,1])>0).all()and(np.diff(right[:,1])>0).all()
 lf=PchipInterpolator(left[:,1],left[:,0]);rf=PchipInterpolator(right[:,1],right[:,0]);pt=side_yz(left[-1],sign)
 syshift=24.767673188287944 if sign>0 else 31.62614661823963
 def lower(y):
   sy=np.clip(((1.612-y)*proj_scale+374/2-syshift)/source_scale,left[0,1]+.05,left[-1,1]-.001)
   t=(sy-left[0,1])/(left[-1,1]-left[0,1]);xl=float(lf(sy));xr=float(rf(sy))
   extra=4*smooth(0,.15,t)*(1-smooth(.62,.90,t));xl-=extra;xr+=extra;width=(xr-xl)*source_scale/proj_scale;row=[]
   for u,front in zip(U,UP):
    _,z=side_yz([xl+(xr-xl)*(u+1)/2,sy],sign);arch=ramp(u);d=lateral_clearance(y,z,sign)+.004+layer
    d+=min(.0035,width*.08)*arch**.9 if front else -.00045*arch;d+=min(.0025,width*.035)*arch**1.2
    row.append([sign*d,y,z])
   return np.asarray(row)
 rows=hybrid_rows(name,pt[0],lower,19);tip=np.array([sign*(lateral_clearance(*pt,sign)+.004+layer),pt[0],pt[1]])
 emit(name,'temples',CROWN_ROOT,rows,tip,{'side_sign':sign,'source_profile_left_rail_px':left.tolist(),'source_profile_right_rail_px':right.tolist(),'coupled_crown_y_m':CROWN_Y,'sector_deg':SECT[name],'layer_m':layer,'source':'Actual f319/f419 visible lower profile hairflow + coupled crown'})
profile_clump('P1 right broad profile feather',1,
 [[180,74],[168,103],[176,157],[190,209],[201,255],[209,304],[202,350]],
 [[180,74],[223,110],[258,160],[280,216],[277,269],[241,320],[202,350]],.006)
profile_clump('P2 left broad profile feather',-1,
 [[380,82],[344,124],[310,181],[297,229],[302,278],[331,318],[379,350]],
 [[380,82],[399,125],[403,180],[397,231],[390,282],[391,322],[379,350]],.008)
def crown_to_free(name,family,a0,a1,end,post,n_pref,steps=24,shift=0,z_level=None):
 ac=(a0+a1)/2;hw=(a1-a0)/2
 rt,rr=ray_skin(0,ac);root=rt+rr*.0075
 thetas=list(range(8,65,8))+np.linspace(64,end,7)[1:].tolist()
 rows=[]
 for th in thetas:
  blend=smooth(64,end,th)
  rows.append(crown_row(th,ac+shift*blend,hw*(1+.04*blend),0,depth=.0033,camber=.0031))
 join=rows[-1];center=ring_centroid(join);side=unit(join[6]-join[0]);deriv=center-ring_centroid(rows[-2]);w=np.linalg.norm(join[6]-join[0])/2
 first=[*center,w,.0025,.003];more,tip,fr=free_rows(center,join,[first]+post,side,np.array(n_pref,float),steps,first_deriv=deriv,flat=family=='rear-length',z_level=z_level)
 emit(name,family,root,rows+more,tip,{'a0':a0,'a1':a1,'theta_join':end,'post_knots_m':post,'join_halfwidth_m':w,'source':'actual observed posterior/temple silhouette flow'})
# Actual F599 rear full-body hair seam point trajectories, 460x530 crop.
# Five outer leaves each have original independent xy rails; high common
# station partition joins them physically to the crown, then source S waves
# and independent tapered ends. Rear image left = physical +X.
BACK_S=.292/146.;BACK_CENTER=np.array([230.,53.]);BACK_TOP=1.789
BACK_RAILS={
 'R1 right outer wave':([[151,102],[146,145],[147,169],[128,196],[108,226],[90,256],[98,283],[113,303],[94,330],[91,344],[103,359],[118,364]],[[151,102],[175,145],[171,169],[157,201],[136,235],[119,262],[123,286],[135,306],[121,334],[126,352],[118,364]]),
 'R2 right flowing blade':([[181,100],[166,171],[143,220],[126,255],[141,283],[146,306],[137,330],[149,355],[140,382]],[[181,100],[201,148],[191,191],[170,235],[151,263],[154,283],[176,306],[178,329],[167,352],[159,371],[140,382]]),
 'R3 broad central S':([[205,100],[199,150],[196,181],[190,228],[185,257],[199,285],[219,305],[232,329],[224,355],[214,378],[214,399],[238,409]],[[205,100],[250,150],[258,178],[259,205],[261,239],[266,265],[253,290],[246,311],[248,333],[246,365],[252,399],[238,409]]),
 'R4 left flowing blade':([[254,100],[260,180],[262,230],[270,265],[260,290],[249,315],[260,337],[286,349],[280,369],[273,390]],[[254,100],[278,145],[288,180],[306,230],[307,257],[290,282],[278,306],[283,322],[300,343],[300,369],[273,390]]),
 'R5 left outer wave':([[278,100],[292,180],[315,225],[332,257],[323,280],[313,304],[326,337],[323,353],[313,377]],[[278,100],[297,110],[308,169],[329,203],[353,237],[367,262],[355,280],[346,300],[368,322],[375,342],[365,355],[343,363],[313,377]])}
# Common real rear visible boundaries through the upper long section: exact
# shared edges, not coincident whole cap surfaces. Each lower blade separate.
BACK_SEAMS=[[[151,102],[146,145],[147,170],[128,196],[108,226],[90,256]],[[173,102],[166,145],[166,170],[151,196],[143,220],[130,250]],[[203,102],[204,145],[205,170],[196,196],[188,226],[184,251]],[[252,102],[256,145],[259,170],[258,196],[264,226],[267,251]],[[278,102],[282,145],[292,170],[301,196],[313,226],[320,251]],[[295,102],[301,145],[308,170],[325,196],[348,226],[367,256]]]
BACK_FUN=[PchipInterpolator(np.asarray(p)[:,1],np.asarray(p)[:,0])for p in BACK_SEAMS]
# Actual F559 left profile trailing hair outlined against background, scaled
# from real source same crown/chin/body head unit; combined video angles nominal.
# Posterior envelope drapes rearward through mid-length then curls forward.
SIDE_DEPTH_Y=np.array([1.075,1.12,1.18,1.24,1.30,1.36,1.42,1.48,1.54,1.60,1.65]);SIDE_DEPTH_Z=np.array([-.182,-.201,-.235,-.263,-.269,-.249,-.217,-.193,-.170,-.148,-.125]);BACK_DEPTH=PchipInterpolator(SIDE_DEPTH_Y,SIDE_DEPTH_Z,extrapolate=True)
def back_x(p):return -(p-BACK_CENTER[0])*BACK_S
def back_pixel_y(y):return BACK_CENTER[1]+(BACK_TOP-y)/BACK_S
def back_z(y,x):
 py=np.clip(back_pixel_y(y),102,256);l=back_x(float(BACK_FUN[0](py)));r=back_x(float(BACK_FUN[-1](py)));half=max(.045,max(abs(l),abs(r)));return float(BACK_DEPTH(y))+.065*(x/max(half,.06))**2

def back_sheet_row(y,xl,xr,level,inner=False,side=0):
 row=[];wid=abs(xl-xr)/2
 for u,front in zip(U,UP):
  x=xl+(xr-xl)*(u+1)/2;arch=ramp(u);z=back_z(y,x)+level
  # Source side silhouette occupies substantial depth. Side-oriented outer
  # crescents carry z variation across the intrinsic width, not thicker
  # capped sheets. Shared inner seam remains unchanged while outer edge
  # curves anterior around the shoulder. Fade at apex through width.
  if side:
   factor=smooth(1.60,1.46,y)*min(1.,wid/.035);z+=abs(side)*.080*factor*(1-np.sign(side)*u)/2
  # Broad thin crescent, gentle bulge toward the viewer of the rear. The
  # two thin surfaces meet at boundaries and taper to one terminal vertex.
  bow=min(.021,.35*wid)*arch**1.32*(1+.19*u*np.sin((1.60-y)*13.0));th=min(.0037,.14*wid)*arch**.83
  z-=bow+(th if front else -.00025*arch)
  row.append([x,y,z])
 return np.asarray(row)

def actual_rear_leaf(name,idx,return_geometry=False):
 left,right=[np.asarray(x,float)for x in BACK_RAILS[name]];assert np.array_equal(left[0],right[0])and np.array_equal(left[-1],right[-1]);lf=PchipInterpolator(left[:,1],left[:,0]);rf=PchipInterpolator(right[:,1],right[:,0]);last=left[-1];tip_y=BACK_TOP-(last[1]-BACK_CENTER[1])*BACK_S;tip_x=back_x(last[0]);ys=CROWN_Y+[1.673,1.661,1.649,1.637,1.625,1.613,1.601,1.589,1.577,1.565,1.553,1.541,1.529,1.517,1.505,1.493,1.481,1.469,1.457]+np.linspace(1.457,tip_y,26)[1:-1].tolist()
 def lower(y):
  sy=back_pixel_y(y);raw=np.clip(sy,left[0,1]+.01,left[-1,1]-.001);cut=np.clip(sy,102,256);l=float(lf(raw));r=float(rf(raw));g=smooth(1.47,1.42,y)
  # Shared rail span at common Y stations, transitioning to source curls.
  sl=float(BACK_FUN[idx](cut));sr=float(BACK_FUN[idx+1](cut));l=(1-g)*sl+g*l;r=(1-g)*sr+g*r
  wid=max(.04,r-l);mid=(r+l)/2; l=mid-wid/2;r=mid+wid/2
  # Layer staggering only after leaves become independent; common crown/upper rails identical.
  level=[.016,-.004,0.,-.005,.014][idx]*smooth(1.47,1.405,y)
  return back_sheet_row(y,back_x(l),back_x(r),level,side=[1.,.28,0.,-.28,-1.][idx])
 rows=[]
 for y in ys:
  g=smooth(1.613,1.54,y)
  if g==0:row=common_crown_row(y,name)
  elif g==1:row=lower(y)
  else:row=(1-g)*common_crown_row(y,name)+g*lower(y)
  rows.append(row)
 tip=np.array([tip_x,tip_y,back_z(tip_y,tip_x)+[.016,-.004,0.,-.005,.014][idx]])
 if return_geometry:return rows,tip,ys
 emit(name,'rear-length',CROWN_ROOT,rows,tip,{'actual_rear_source_frame':599,'source_left_rail_px':left.tolist(),'source_right_rail_px':right.tolist(),'source_profile_frame':559,'shared_upper_stations_y_m':ys[:30],'source':'actual rear S-wave projected rail and profile posterior depth; five independently closed tapered crescent leaves, shared physical boundaries above transition'})
# Actual F599/F379 central top feather tapers to x≈220,y≈242 instead
# of one uninterrupted plate from crown to lower hem. Keep the original
# central crown sector, taper its own feather; a separate lower curved
# crescent begins at an actual anterior vertex behind the top feather.
CENTRAL_TOP_LEFT=np.array([[205,100],[201,133],[202,155],[208,181],[214,205],[218,228],[220,246]],float)
CENTRAL_TOP_RIGHT=np.array([[205,100],[247,133],[247,155],[244,181],[235,205],[226,228],[220,246]],float)
CENTRAL_LOWER_LEFT=np.array([[221,170],[200,191],[198,211],[190,235],[185,257],[199,285],[219,305],[232,329],[224,355],[214,378],[214,399],[238,409]],float)
CENTRAL_LOWER_RIGHT=np.array([[221,170],[254,191],[259,211],[261,239],[266,265],[253,290],[246,311],[248,333],[246,365],[252,399],[238,409]],float)
def central_top_feather(name):
 left,right=CENTRAL_TOP_LEFT,CENTRAL_TOP_RIGHT;lf=PchipInterpolator(left[:,1],left[:,0]);rf=PchipInterpolator(right[:,1],right[:,0]);pt=left[-1];tip_y=BACK_TOP-(pt[1]-BACK_CENTER[1])*BACK_S;tip_x=back_x(pt[0]);ys=CROWN_Y+[1.673,1.661,1.649,1.637,1.625,1.613,1.601,1.589,1.577,1.565,1.553]+np.linspace(1.553,tip_y,13)[1:-1].tolist()
 rows=[]
 for y in ys:
  g=smooth(1.613,1.54,y)
  if g==0:row=common_crown_row(y,name)
  else:
   py=back_pixel_y(y);v=np.clip(py,left[0,1]+.01,left[-1,1]-.001);v2=np.clip(py,102,256);l=float(lf(v));r=float(rf(v));blend=smooth(1.577,1.495,y)
   l=(1-blend)*float(BACK_FUN[2](v2))+blend*l;r=(1-blend)*float(BACK_FUN[3](v2))+blend*r
   low=back_sheet_row(y,back_x(l),back_x(r),-.005*smooth(1.577,1.49,y))
   row=(1-g)*common_crown_row(y,name)+g*low if g<1 else low
  rows.append(row)
 tip=np.array([tip_x,tip_y,back_z(tip_y,tip_x)-.005]);emit(name,'rear-length',CROWN_ROOT,rows,tip,{'actual_rear_source_frame':599,'actual_close_rear_frame':379,'source_left_rail_px':left.tolist(),'source_right_rail_px':right.tolist(),'source':'Actual short central upper feather ends near f599 x220,y246; common original crown sector, independent tapered posterior layer, no full-length plate.'})
def central_lower_feather():
 parent=next(t for t in meshes if t['name']=='R3 broad central S');v=np.asarray(parent['P']);rr=v[np.abs(v[:,1]-1.577)<1e-7];assert len(rr)==12;root=rr[np.argmax(rr[:,2]-.6*np.abs(rr[:,0]))];y0=root[1]
 # The original G21 long S-wave rail is already validated for coverage and
 # shape. Reuse its *procedural* lower section generator, not old mesh data.
 # A newly separated shorter top feather and exact lower parent attachment
 # preserve the original lower envelope instead of inventing a second broad
 # unrelated patch. Slight positive depth only while upper feather overlaps.
 old_rows,old_tip,old_y=actual_rear_leaf('R3 broad central S',2,True);sel=[i for i,y in enumerate(old_y)if y<y0-1e-8];keep=sel[:6]+np.array(sel[6:])[np.unique(np.round(np.linspace(0,len(sel[6:])-1,min(20,len(sel[6:])))).astype(int))].tolist();rows=[]
 for i in keep:
  y=old_y[i];row=old_rows[i].copy();depth=.016*(1-smooth(1.560,1.577,y))*smooth(1.365,1.465,y);row[:,2]+=depth
  rows.append(row)
 emit('R6 central lower S curl','rear-length',root,rows,old_tip,{'actual_rear_source_frame':599,'original_G21_lower_source_rails_px':BACK_RAILS['R3 broad central S'],'physical_attachment':{'parent_clump':parent['name'],'exact_parent_vertex_m':root.tolist()},'source':'Actual validated lower S-wave procedural rails reused; short upper feather physically separate. Old shared lower envelope preserved, modest anterior layer separation only in upper overlap.'})
for i,name in enumerate(BACK_RAILS):
 if i==2:central_top_feather(name)
 else:actual_rear_leaf(name,i)

def free_leaf(name,family,K,n_pref,s_hint,steps,z_level=None):
 K=np.array(K,float);rt=K[0,:3];tip=K[-1,:3]
 rows,tip,fr=free_rows(rt,None,K,np.array(s_hint,float),np.array(n_pref,float),steps,root=True,flat=family=='inner',z_level=z_level)
 emit(name,family,rt,rows,tip,{'knots_m':K.tolist(),'source':'actual observed lower layer/negative spaces'})
# Interior staggered leaves layer forward (closer to torso), never a single backing sheet.
free_leaf('T1 left layered temple arc','temples',[
 [-.119,1.667,-.042,0,0,0],[-.138,1.608,-.03,.013,.0017,.0026],[-.145,1.562,-.006,.013,.0018,.0027],[-.137,1.537,.027,.009,.0015,.0024],[-.116,1.544,.047,0,0,0]],[-.95,0,.22],[1,0,0],18)
free_leaf('T2 right upward temple flick','temples',[
 [.117,1.671,-.045,0,0,0],[.130,1.614,-.029,.014,.002,.0026],[.150,1.586,-.024,.015,.0019,.0026],[.169,1.577,-.008,.011,.0016,.0025],[.178,1.596,.003,0,0,0]],[.91,0,.20],[1,0,0],18)
# Actual lower secondary branches emerge below the source overlap zone. No
# inherited rear-long duplicate strips reaching into the crown. Their upper
# apex starts behind the outer leaf at its physical surface; separate depth
# layer becomes visible in lower parted tips/negative spaces only.
def secondary_rear_leaf(name,left,right):
 l=np.asarray(left,float);r=np.asarray(right,float);assert np.array_equal(l[0],r[0])and np.array_equal(l[-1],r[-1]);lf=PchipInterpolator(l[:,1],l[:,0]);rf=PchipInterpolator(r[:,1],r[:,0]);p0,p1=l[[0,-1]];y0=BACK_TOP-(p0[1]-BACK_CENTER[1])*BACK_S;y1=BACK_TOP-(p1[1]-BACK_CENTER[1])*BACK_S;x0,x1=back_x(p0[0]),back_x(p1[0]);root=np.array([x0,y0,back_z(y0,x0)+.005]);rows=[]
 for t in np.linspace(0,1,24)[1:-1]:
  y=y0+(y1-y0)*t;py=back_pixel_y(y);a,b=back_x(float(lf(py))),back_x(float(rf(py)));level=.005+(.095 if name.startswith(('U1','U3')) else .062)*smooth(0,.19,t);rows.append(back_sheet_row(y,a,b,level,True,side=.46 if name.startswith('U3') else -.46 if name.startswith('U1') else 0.))
 tip=np.array([x1,y1,back_z(y1,x1)+(.100 if name.startswith(('U1','U3')) else .067)]);emit(name,'inner',root,rows,tip,{'source_frame':599,'actual_source_left_px':l.tolist(),'actual_source_right_px':r.tolist(),'attachment':'hidden under outer original rear leaves at source lower overlap; progressively offset anterior to outer silhouette'})
# Re-traced the actual persistent interior source coverage gaps in the
# G16 stock rear projection (source F599, same physical head scale). Target
# rails are local visible negative-space complements, not widened outer
# silhouette or generated geometry. Retain lower actual source tapered tips.
secondary_rear_leaf('U1 left underlayer',[[262,212],[256,240],[257,270],[252,285],[273,315],[282,330],[257,345],[250,360],[243,375],[245,390],[252,398]],[[262,212],[270,240],[273,270],[300,285],[303,315],[303,330],[290,345],[289,360],[283,375],[262,390],[252,398]])
secondary_rear_leaf('U2 center underlayer',[[185,205],[176,225],[175,255],[178,285],[183,315],[170,345],[169,360],[174,375],[175,390],[192,398],[205,405]],[[185,205],[193,225],[189,255],[206,285],[232,315],[234,345],[228,360],[219,375],[218,390],[212,398],[205,405]])
secondary_rear_leaf('U3 right underlayer',[[130,235],[115,255],[116,270],[118,285],[126,300],[125,315],[116,330],[118,345],[117,360],[123,375],[141,383]],[[130,235],[131,255],[140,270],[146,285],[150,300],[148,315],[142,330],[150,345],[148,360],[146,375],[141,383]])
free_leaf('S1 left shoulder S','side-length',[
 [-.107,1.690,-.056,0,0,0],[-.146,1.567,-.025,.016,.0025,.0026],[-.100,1.488,-.012,.026,.007,.0032],
 [-.116,1.418,-.039,.031,.008,.003],[-.165,1.35,-.069,.030,.008,.003],[-.146,1.291,-.088,.022,.005,.0026],[-.126,1.246,-.071,.009,.002,.002],[-.151,1.263,-.062,0,0,0]],[-.80,0,.60],[1,0,0],26)
free_leaf('S2 right shoulder S','side-length',[
 [.107,1.690,-.056,0,0,0],[.148,1.568,-.026,.017,.0025,.0026],[.108,1.488,.006,.027,.007,.0032],
 [.120,1.418,-.032,.031,.008,.003],[.171,1.348,-.074,.031,.008,.003],[.145,1.291,-.087,.023,.005,.0026],[.130,1.252,-.076,.009,.002,.002],[.155,1.267,-.065,0,0,0]],[.80,0,.60],[1,0,0],26)
# Attach the two independent nape transition leaves to exact original outer
# rear vertices near their physical visible emergence at y=1.589. Earlier
# trial duplicated an entire upper path and crossed the outer crown shell
# y1.58..1.64; source observed corridor only starts below ear, y≈1.52.
# The root is now a real source-owned shared geometric point, not a floating
# tape or a full hidden redundant clump from the top of the head.
def attach_nape(name,outer,sign,post):
 q=next(t for t in meshes if t['name'].startswith(outer));V=np.asarray(q['P']);band=V[abs(V[:,1]-1.589)<1e-7];assert len(band)==12
 root=band[np.argmax(band[:,2])];free_leaf(name,'side-length',[[*root,0,0,0]]+post,[sign*.95,0,.18],[0,0,sign*-1],25)
 author[-1]['physical_attachment']={'parent_clump':q['name'],'exact_parent_vertex_m':root.tolist(),'source':'Observed profile nape/side hair starts behind ear; exact parent anterior surface attachment and no duplicate upper crown strip.'}
attach_nape('M1 left nape transition','R5',-1,[
 [-.104,1.555,-.052,.012,.0035,.0026],[-.087,1.519,-.052,.031,.006,.0030],[-.073,1.477,-.043,.033,.007,.0031],[-.088,1.428,-.050,.027,.006,.0029],[-.105,1.367,-.078,.022,.005,.0027],[-.104,1.314,-.088,.012,.003,.002],[-.119,1.290,-.078,0,0,0]])
attach_nape('M2 right nape transition','R1',1,[
 [.106,1.555,-.050,.014,.0035,.0026],[.089,1.519,-.048,.032,.006,.0030],[.075,1.477,-.041,.034,.007,.0031],[.090,1.428,-.048,.028,.006,.0029],[.108,1.367,-.079,.024,.005,.0027],[.105,1.314,-.089,.013,.003,.002],[.121,1.287,-.079,0,0,0]])
free_leaf('C1 left exposed ear curl','temples',[
 [-.115,1.642,-.022,0,0,0],[-.128,1.58,-.038,.009,.0015,.002],[-.130,1.544,-.010,.008,.0015,.002],[-.126,1.523,.011,.006,.001,.0015],[-.106,1.519,.026,.004,.001,.001],[-.098,1.529,.032,0,0,0]],[-.65,0,.76],[1,0,0],18)
free_leaf('C2 right short cheek curl','temples',[
 [.115,1.642,-.022,0,0,0],[.136,1.586,-.015,.010,.0015,.0025],[.136,1.545,.021,.012,.002,.0028],[.120,1.522,.042,.009,.0015,.0024],[.101,1.534,.061,0,0,0]],[.65,0,.76],[1,0,0],18)
# Thin source left arc set into the side group, not a crossing handle over the front fringe.
free_leaf('L1 left delicate outer arc','temples',[
 [-.057,1.770,-.013,0,0,0],[-.104,1.747,.015,.005,.0014,.0018],[-.143,1.687,.019,.006,.0015,.002],[-.151,1.638,.011,.007,.0015,.002],[-.158,1.594,.012,.005,.001,.0015],[-.140,1.577,.021,0,0,0]],[-.6,0,.8],[1,0,0],23)
# Actual source ahoge: crescent silhouette, broad shallow centre, small single apex.
cow=np.array([[.005,1.783,.014,0,0,0],[-.017,1.808,.015,.008,.002,.0025],[-.032,1.840,.016,.019,.003,.003],[-.014,1.871,.017,.018,.003,.003],[.022,1.881,.018,.013,.002,.002],[.049,1.867,.019,.006,.0015,.0015],[.056,1.852,.019,0,0,0]],float)
cr,cd=ray_skin(0,0);cow[:,:3]+=cr+cd*.0075-cow[0,:3]
free_leaf('A1 spring cowlick','cowlick',cow,[0,0,1],[1,0,0],24)
# Actual f239 slender center-right secondary sweep, observed as a separate
# narrow taper beside the dominant B4 lock (tip ≈x344,y287). Root adheres to
# exact existing B4 crown section, not a whole extra cap.
def center_front_wisp():
 parent=next(q for q in meshes if q['name']=='B4 right central feather');v=np.asarray(parent['P']);r=v[abs(v[:,1]-1.745)<1e-7];assert len(r)==12
 target=source_xy([292,108])[0];root=r[np.argmin(abs(r[:,0]-target)+.15*abs(r[:,2]-r[:,2].max()))];y0=root[1]
 l=np.array([[292,108],[282,137],[287,176],[292,211],[307,244],[330,273],[346,287]],float);rr=np.array([[292,108],[305,137],[314,176],[321,211],[332,244],[342,273],[346,287]],float);lf=PchipInterpolator(l[:,1],l[:,0]);rf=PchipInterpolator(rr[:,1],rr[:,0]);pt=source_xy(l[-1]);y1=pt[1];rows=[]
 for t in np.linspace(0,1,18)[1:-1]:
  y=y0+(y1-y0)*t;sy=np.clip(((1.612-y)*proj_scale+374/2-source_shift[1])/source_scale,l[0,1]+.01,l[-1,1]-.001);xl=float(lf(sy));xr=float(rf(sy));w=max(.0002,(xr-xl)*source_scale/proj_scale);blend=smooth(0,.17,t);row=[]
  for u,fr in zip(U,UP):
   x,_=source_xy([xl+(xr-xl)*(u+1)/2,sy]);x=(1-blend)*root[0]+blend*x;arch=ramp(u);z=coherent_front_z(x,y)+.016+min(.0028,.14*w)*arch**1.1+(min(.0018,.12*w)*arch**.83 if fr else -.00025*arch);z=(1-blend)*root[2]+blend*z;row.append([x,y,z])
  rows.append(np.asarray(row))
 tip=np.array([pt[0],pt[1],coherent_front_z(*pt)+.016]);emit('B6 slender center sweep','bangs',root,rows,tip,{'actual_front_source_frame':239,'source_left_rail_px':l.tolist(),'source_right_rail_px':rr.tolist(),'physical_attachment':{'parent_clump':parent['name'],'exact_parent_vertex_m':root.tolist()},'source':'Actual narrow secondary tapered wisp beside main B4; fixed front depth and exact original crown attachment.'})
central_lower_feather()
center_front_wisp()
# G12 targeted repair bands, based on actual G11 strict intersection witnesses.
# Each band has lower-out/low/full-high/upper-out support; local lateral or
# anterior shift vanishes outside it. Original clump root and apex remain
# attached. Deliberate cowlick root overlap is retained for later attachment.
REPAIR={k:v for k,v in {'R1': ([1.45, 1.525, 1.588, 1.613], [0.024, 0.0, 0.0]), 'R3': ([1.45, 1.538, 1.578, 1.613], [-0.016, 0.0, 0.0]), 'R4': ([1.45, 1.54, 1.59, 1.613], [0.0, 0.0, 0.0]), 'R5': ([1.45, 1.535, 1.589, 1.613], [-0.008, 0.0, 0.0]), 'T1': ([1.55, 1.619, 1.659, 1.667], [-0.008, 0.0, 0.0]), 'T2': ([1.59, 1.638, 1.663, 1.671], [0.00565685424949238, 0.0, -0.00565685424949238]), 'U1': ([1.49, 1.535, 1.589, 1.614], [0.0, 0.0, 0.0]), 'U2': ([1.5, 1.548, 1.575, 1.612], [0.0, 0.0, -0.016]), 'U3': ([1.49, 1.534, 1.588, 1.614], [-0.008, 0.0, 0.0]), 'S1': ([1.49, 1.56, 1.678, 1.69], [-0.024, 0.0, 0.0]), 'S2': ([1.51, 1.6, 1.679, 1.69], [0.008, 0.0, 0.0]), 'C1': ([1.53, 1.575, 1.624, 1.642], [0.0, 0.0, 0.016]), 'C2': ([1.55, 1.59, 1.623, 1.642], [-0.008, 0.0, 0.0])}.items() if k.startswith(('C','T'))}
REPAIR['U3']=([1.38,1.405,1.420,1.445],[0.,0.,.008])
REPAIR['S1']=([1.507,1.539,1.678,1.690],[-.01131370849898476,0.,-.01131370849898476])
REPAIR['S2']=([1.535,1.575,1.680,1.690],[0.,0.,-.016])
for m,a in zip(meshes,author):
 code=m['name'].split()[0]
 if code not in REPAIR:continue
 band,delta=REPAIR[code];v=np.asarray(m['P'],float);delta=np.asarray(delta,float)
 w=np.array([smooth(band[0],band[1],y)*(1-smooth(band[2],band[3],y)) for y in v[:,1]])
 # endpoints stay exact: these are separately authored semantic closed leaves.
 w[0]=w[-1]=0.;v+=w[:,None]*delta[None,:];m['P']=v.tolist()
 a['localized_clearance_repair']={'band_support_y_m':band,'offset_m':delta.tolist(),'root_and_tip_exact':True,'original_source':'G11 actual strict interclump witnesses; no geometry moved outside the affected clump/band'}
out={'schema':'willow-segmented-groom.v28-pre','head_mesh_sha256':hashlib.sha256(HEAD.read_bytes()).hexdigest(),'reference_video_sha256':'e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b','design':'Original common-Y scalp-partitioned tapered clumps, synchronized shared crown sector boundaries, independent free curl guide knots and thin cambered crescent sections. No global scalp or backing mesh. Targeted smooth clearance shifts only in observed overlap bands and asymmetric late fringe taper corrections. Exact inverted actual physical crown boundary mapping from observed front seams, preserving shared boundaries. Actual rear F599 seam/S-wave rails and F559 posterior profile replace unrelated free rear strips, new independent lower secondary curls and source shoulder paths; physical tilted-crescent outer temple wrap protects eye visibility; rear clump side-depth sweep and real shoulder S curves; selected secondary locks re-traced from persistent interior F599 source coverage gaps in verified G16 stock rear silhouette. Actual both side source long region coverage corridors guide re-routed shoulder strands and two independent narrow nape transition crescents with fuller oriented depth volume; nape transition leaves deliberately assigned interior lateral depth ownership rather than intersecting side shoulder/rear layers. Nape transition roots attach to exact anterior vertices on the original outer rear leaves at the observed side emergence, removing redundant intersected upper paths. The actual source central short swept upper feather and independently tapered lower S curl replace one full-length center plate at comparable combined topology budget; reuse of independently validated G21 lower procedural S-wave rails, earlier exact root and limited physical depth offset preserve prior coverage. No global visible cap.','meshes':meshes}
D=P/'dist';D.mkdir(exist_ok=True)
(D/'groom-G28-pre.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
(D/'groom-G28-pre-authoring.json').write_text(json.dumps({'source':out['design'],'head_mesh_sha256':out['head_mesh_sha256'],'parts':author,'totalV':sum(x['V']for x in author),'totalT':sum(x['T']for x in author)},indent=2)+'\n')
print('Actual',len(meshes),'clumps, V/T',sum(x['V']for x in author),sum(x['T']for x in author), 'sha',hashlib.sha256((D/'groom-G28-pre.json').read_bytes()).hexdigest())
