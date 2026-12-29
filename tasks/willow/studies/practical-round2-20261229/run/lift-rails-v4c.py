"""Lift newly measured source projection rails to an editable native rest gauge.
Actual carrier head & retained torso skin are queried via ray intersection.
Uncalibrated secondary image matching is an explicit height-envelope depth prior.
No prior hair geometry enters the lift or construction.
"""
from pathlib import Path
import hashlib,json,sys,math,time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from PIL import Image
D=Path(__file__).resolve().parent.parent
R=D/'frozen-kit'
sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
m=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_WILLOW_REAR_RETURN_WORK}/candidate.glb'))
head=next(p for p in m.parts() if p.name=='head/0')
bodyparts=[p for p in m.parts() if any(q in p.name for q in ('upper torso','corset','neckline','coat sleeve','turned sleeve cuff','off-shoulder','long coat tail','central coat return','coat visible hem'))]
T=json.loads((D/'run/source-traced-rails-v4c.json').read_text())
G=json.loads((D/'preflight/source-gauge.json').read_text())['head_sheet']
HAIR_P=Image.open(D/'source/sheet-head-000.png').convert('RGB')
# Actual visible source swatches (fixed pixels selected from observed hair; no native material).
refswatch=np.asarray([HAIR_P.getpixel(q)for q in [(281,75),(275,110),(205,140),(350,100),(195,170),(180,300),(400,250)]])
pigment=np.median(refswatch,axis=0)
def unit(v):return v/max(np.linalg.norm(v),1e-12)
def clamp(x,l=0.,h=1.):return max(l,min(h,x))
def smooth(x):v=clamp(x);return v*v*(3-2*v)
def mix(a,b,t):return (1-t)*a+t*b
class RayTable:
 def __init__(self,parts,axis):
  self.axis=axis;self.paxis=[i for i in range(3)if i!=axis];tri=np.concatenate([p.points[p.triangles]for p in parts],axis=0)
  self.tri=tri;p=tri[:,:,self.paxis];self.lo=p.min(1);self.hi=p.max(1);self.a=p[:,0];self.e=p[:,1]-self.a;self.f=p[:,2]-self.a;self.det=self.e[:,0]*self.f[:,1]-self.e[:,1]*self.f[:,0]
 def hit(self,q,sign):
  q=np.asarray(q);ids=np.where(((self.lo-1e-10<=q)&(self.hi+1e-10>=q)).all(1)&(abs(self.det)>1e-16))[0]
  if not len(ids):return None
  d=q-self.a[ids];e=self.e[ids];f=self.f[ids];dt=self.det[ids]
  u=(d[:,0]*f[:,1]-d[:,1]*f[:,0])/dt;v=(e[:,0]*d[:,1]-e[:,1]*d[:,0])/dt
  hit=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)
  if not hit.any():return None
  z=self.tri[ids[hit],:,self.axis];u,v=u[hit],v[hit];p=z[:,0]+u*(z[:,1]-z[:,0])+v*(z[:,2]-z[:,0])
  return float(p.max() if sign>0 else p.min())
rays={i:RayTable([head],i)for i in (0,2)}
bodyray=RayTable(bodyparts,2)
bodyside=RayTable(bodyparts,0)
# Source side envelope: exact manually selected observed profile x values on source sheet.
dep=np.asarray(T['side_depth_envelope']['rows'],float)
dv=PchipInterpolator(dep[:,0],dep[:,1:],axis=0)
coll=np.asarray(T['rear_width_envelope']['rows'],float)
rv=PchipInterpolator(coll[:,0],coll[:,1:],axis=0)
scaleBody=1.70/(855-60)
def rear_depth(y_px,x_local,layer):
 ycl=np.clip(y_px,dep[0,0],dep[-1,0]);back,inner=(dv(ycl)-843)*scaleBody
 lx,rx=rv(np.clip(y_px,coll[0,0],coll[-1,0]));center=(lx+rx)/2;radius=max((rx-lx)/2,9)
 u=clamp(abs(x_local-center)/radius,0,.985)
 # Independent positive depth spread, measured side and rear silhouettes, curved rear volume.
 z=inner+(back-inner)*math.sqrt(max(.06,1-u*u))
 # Small declared ordering depth: strongest differences at freely hanging part, not at crown.
 strength=smooth((y_px-82)/120)
 offset=layer*(.0026+.0058*strength)
 return float(z-offset)
def h_world(source,p):
 if source.startswith('head'):
  yaw=0 if source=='head0' else int(source[4:]);g=G[str(yaw)];s=g['scale_m_per_px'];y=g['anchor_world_y_m']+(g['y_anchor_px']-p[1])*s
  u=(p[0]-g['x0_px'])*s
  return float(u),float(y)
 if source=='body180':return -(p[0]-148)*scaleBody, (855-p[1])*scaleBody
 if source=='body000':return (p[0]-200)*1.70/(856-60),(856-p[1])*1.70/(856-60)
 if source=='body270':return (p[0]-843)*scaleBody,(855-p[1])*scaleBody
 raise KeyError(source)
def lift(lock,p,t=0.):
 source,side,layer=lock['source'],lock['side'],lock['layer'];u,y=h_world(source,p)
 if side=='rear':
  x=u;z=rear_depth(p[1],p[0],layer)
  if lock.get('near_neck_layer'):
   # Actual head profile right-side near-hair inner boundary x ~201-212
   # at y169..260, body side actual near edge from measured envelope.
   # This is explicit inner depth track distinct from outer rear volume.
   profy=np.clip(p[1],dep[0,0],dep[-1,0]);outer,inner=(dv(profy)-843)*scaleBody
   hx=float(np.interp(np.clip(y,1.38,1.56),[1.38,1.43,1.48,1.53,1.56],[212,211,208,205,201]))
   headInner=min(-.028,(hx-208)*.00126)
   blendBody=smooth((1.48-y)/.18)
   ni=mix(headInner,inner,blendBody)
   # Separate gradual inner ranks with a 12-24mm near-neck range, actual
   # carrier head/body clearance is subsequently enforced.
   z=ni-.012-.006*abs(layer+2)
   z=min(z,inner-.004)
  hit=rays[2].hit([x,y],-1)
  if hit is not None:
   # Actual scalp ray drives root; visible side envelope takes over smoothly further down.
   blend=smooth((1.645-y)/.16)
   supported=hit-(.0035+max(0,layer)*.0017)
   z=mix(supported,z,blend)
  elif y>1.68:
   # Outside actual skin near crown; explicitly inferred rounded support.
   z=mix(-.020-layer*.0018,z,smooth((1.716-y)/.045))
  return np.array([x,y,z]),hit is not None
 if side=='front':
  x=u;hit=rays[2].hit([x,y],+1)
  if hit is None:
   # Nearest source-ray support is a bound only: outside actual head use a rounded
   # side/crown prior, which avoids dragging a sheet into an unsupported face.
   if y>1.69:
    z=.015+.025*smooth((1.725-y)/.040)
   else:
    xx=np.sign(x)*min(abs(x),.082)
    q=rays[2].hit([xx,y],+1)
    z=(q if q is not None else .06)-.030*smooth((abs(x)-.08)/.070)
  else:z=hit+.004+layer*.0016
  if y<1.555 and abs(x)<.070:z+=.003
  return np.array([x,y,z]),hit is not None
 if side=='side':
  sign=1 if source=='head90' else -1;z=-u if source=='head90' else u
  hit=rays[0].hit([y,z],sign)
  # Source front/side outer side projection establishes hanging width, not a physical ray hit.
  free= .086 + .048*smooth((1.61-y)/.12) + .020*smooth((1.48-y)/.22)
  if y>1.68:free=max(.018,.095*smooth((1.73-y)/.075))
  if abs(z)>.115:free*=max(.60,1.0-(abs(z)-.115)*2.3)
  if 'ear |' in lock['name'].lower():free=.079+.013*smooth((1.58-y)/.12)
  if hit is not None:x=sign*mix(sign*hit+(.0025 if layer<=-4 else .004+max(0,layer)*.002),free,smooth((1.58-y)/.115))
  else:x=sign*free
  return np.array([x,y,z]),hit is not None
 if side=='frontside':
  x=u;depthY=(855-(y/scaleBody));ycl=np.clip(depthY,dep[0,0],dep[-1,0]);back,inner=(dv(ycl)-843)*scaleBody
  # Source front visible outside shoulders uses middle-back range of actual profile;
  # side long locks don't get fabricated exact paired depth.
  z=inner+(back-inner)*.10+(-.004*layer)
  hit=rays[2].hit([x,y],-1)
  if hit is not None and y>1.47:z=mix(hit-.004,z,smooth((1.60-y)/.13))
  return np.array([x,y,z]),hit is not None
 if side=='longside':
  z=u;sign=lock['longside_sign'];v=np.asarray(lock['secondary_front_rows']);cent=(v[:,1]+v[:,2])*.5
  cx=float(np.interp(np.clip(p[1],v[0,0],v[-1,0]),v[:,0],cent));xx=(cx-200)*1.70/(856-60)
  # Front actual corresponding lateral region, with a small side-thickness
  # support and native garment ray protection. No asserted physical correspondence.
  hit=rays[0].hit([y,z],sign)
  x=sign*max(.083,abs(xx))
  if hit is not None:x=sign*mix(sign*hit+.004,abs(x),smooth((1.60-y)/.17))
  return np.array([x,y,z]),hit is not None
 if side=='neckcurl':
  x=u;C=controls(lock);L0,R0=map(np.array,zip(*C));ctr=(L0+R0)/2
  ts0=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ctr,axis=0),axis=1))];ts0/=ts0[-1]
  g=G['270' if lock['secondary_profile']=='head270' else '90']
  xp=float(PchipInterpolator(ts0,lock['profile_x_at_station'])(t))
  z=(xp-g['x0_px'])*g['scale_m_per_px']*(1 if lock['secondary_profile']=='head270' else -1)
  xmid=float(PchipInterpolator(ts0,ctr[:,0])(t));xmid=(xmid-G['0']['x0_px'])*G['0']['scale_m_per_px']
  z+=.18*(abs(x)-abs(xmid))+.010
  hit=rays[2].hit([x,y],+1)
  if hit is not None:z=max(z,hit+.0045)
  return np.array([x,y,z]),hit is not None
 if side=='cowlick':
  x=u
  # Front hook orientation, source profile indicates appreciable volume.
  z=.015+.014*math.cos((x+.02)*20)+.010*smooth((y-1.73)/.07)
  return np.array([x,y,z]),False
 raise KeyError(side)
def source_image(src):
 if src.startswith('head'):
  yaw=0 if src=='head0' else int(src[4:]);return Image.open(D/'source'/f'sheet-head-{yaw:03}.png').convert('RGB')
 yaw=0 if src=='body000' else 270 if src=='body270' else 180
 return Image.open(D/'source'/f'sheet-body-{yaw:03}.png').convert('RGB')
def sample_color(lock,controls):
 im=source_image(lock['source']);s=[]
 for a,b in controls:
  for q in [.24,.4,.60,.76]:
   x,y=np.rint(mix(a,b,q)).astype(int)
   if lock['source']=='body270':x-=710
   if x<1 or y<1 or x>=im.width-1 or y>=im.height-1:continue
   col=np.asarray(im.getpixel((int(x),int(y))),float)
   # Pale yellow hair, reject dark strokes, pink flesh and paper.
   if 213<=col[0]<=255 and 190<=col[1]<=248 and 150<=col[2]<=225 and col[0]-col[2]>=27 and col[0]-col[1]>=6:
    s.append(col)
 c=np.median(s,axis=0)if len(s)>=5 else pigment
 # Source body cloth and paper are not used as hair target; bound to definitive head swatches.
 c=np.clip(c,pigment-[8,13,18],pigment+[4,6,8])
 return c.tolist(),len(s)
def controls(lock):
 if 'rail_pairs'in lock:return [(np.array(l,float),np.array(r,float))for l,r in lock['rail_pairs']]
 return [(np.array([l,y],float),np.array([r,y],float))for y,l,r in lock['rows']]
def depthen(w,t,lock):
 # Authored independent physical roof & underside heights. Width guard only prevents collapsed tips.
 side=lock['side'];fac=lock['thickness_scale']*(.72 if side in ('rear','front','side') and lock['layer']>-4 else 1.);taper=max(.20,math.sin(math.pi*t)**.46)
 H={'rear':.012,'front':.0076,'side':.0088,'frontside':.010,'longside':.010,'neckcurl':.007,'cowlick':.0045}[side]*fac
 B={'rear':.0025,'front':.00165,'side':.0022,'frontside':.0023,'longside':.0022,'neckcurl':.0018,'cowlick':.002}[side]*fac
 # Source visible asymmetry: independent camber varies over longitudinal region.
 h=min(H*(.45+.55*taper),.28*w)
 b=min(B*(.55+.45*taper),.10*w)
 return h,b
def sampled(lock):
 C=controls(lock);L,R=map(np.array,zip(*C));ctr=(L+R)/2
 ts=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ctr,axis=0),axis=1))];ts/=ts[-1]
 dense=np.unique(np.r_[np.linspace(0,1,65),ts]);left=PchipInterpolator(ts,L,axis=0)(dense);right=PchipInterpolator(ts,R,axis=0)(dense)
 left0=left.copy();right0=right.copy()
 curl_rail_max_delta_px=0.;curl_min_halfwidth_px=None
 if lock.get('source_tip_curve') or lock['side']=='neckcurl':
  # Actual v4 strict own intersections only on the newly curved paired
  # terminals. Preserve measured center trace; fit a consistent 2D tangent
  # normal and observed thickness function, with local curvature/adjacent
  # branch width bound. This prevents physically crossing offset rails.
  cf=PchipInterpolator(ts,ctr,axis=0);cent=cf(dense)
  d1=cf(dense,1);d2=cf(dense,2);sp=np.linalg.norm(d1,axis=1)
  grad=np.gradient(cent,axis=0)
  bad=sp<1e-7;d1[bad]=grad[bad];sp=np.linalg.norm(d1,axis=1)
  normal=np.column_stack((-d1[:,1],d1[:,0]))/np.maximum(sp[:,None],1e-10)
  if np.dot(normal[0],R[0]-L[0])<0:normal=-normal
  rawh=.5*np.linalg.norm(right0-left0,axis=1)
  per=.5*abs(np.sum((right0-left0)*normal,axis=1))
  h=np.minimum(rawh,np.maximum(.62,per))
  curv=abs(d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0])/np.maximum(sp**3,1e-12)
  rad=1/np.maximum(curv,1e-9);h=np.minimum(h,np.maximum(.60,.65*rad))
  # If two nonlocal branches of a curved tip nearly meet, bound both widths
  # rather than asking closure triangulation to hide self-overlap.
  arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(cent,axis=0),axis=1))]
  for i in range(len(h)):
   ids=np.where(abs(arc-arc[i])>max(18.,3*rawh[i]))[0]
   if len(ids):h[i]=min(h[i],max(.58,.43*float(np.linalg.norm(cent[ids]-cent[i],axis=1).min())))
  h=np.maximum(.5,np.minimum(h,gaussian_filter1d(h,1.6,mode='nearest')+.5))
  left=cent-normal*h[:,None];right=cent+normal*h[:,None]
  curl_rail_max_delta_px=float(max(np.max(np.linalg.norm(left-left0,axis=1)),np.max(np.linalg.norm(right-right0,axis=1))));curl_min_halfwidth_px=float(h.min())
 # Source adjacent interior rails may be ambiguously traced across the same
 # drawn pen line. Match their local source ownership with a narrow overlap
 # (2 px body / 3 px head), not wholesale narrowing or independent outline warp.
 group=('rear' if lock['name'].startswith('Rear |') else 'front' if lock['name'].startswith('Fringe |') else None)
 if group:
  siblings=[a for a in T['locks']if a is not lock and a['name'].startswith('Rear |' if group=='rear' else 'Fringe |')]
  gap=2.0 if group=='rear' else 3.0
  for i,(a,b)in enumerate(zip(left,right)):
   y=(a[1]+b[1])/2;c=(a[0]+b[0])/2;lo,hi=a[0],b[0]
   for sib in siblings:
    K=np.asarray(sib['rows']);cy=K[:,0]
    if y<cy.min()or y>cy.max():continue
    u,v=[float(np.interp(y,cy,K[:,k]))for k in (1,2)];cc=(u+v)/2
    if abs(c-cc)<.22*(hi-lo+v-u):continue # genuine crossing in projection: handle by explicit layer order
    if cc<c and v>lo+gap:
     lo=max(lo,min(c-.75,(lo+v)/2-gap/2))
    if cc>c and u<hi-gap:
     hi=min(hi,max(c+.75,(hi+u)/2+gap/2))
   if hi-lo>=1.5:left[i,0],right[i,0]=lo,hi
 # Bounded continuous transition of the same measured local interior-partition
 # corrections; preserve original outer control rails, no new source reading.
 if group:
  dl=left[:,0]-left0[:,0];dr=right[:,0]-right0[:,0]
  K=np.exp(-((dense[:,None]-dense[None,:])/.042)**2);K/=K.sum(1,keepdims=True)
  c0=left0[:,0]+K@dl;c1=right0[:,0]+K@dr
  ok=(c1-c0)>=1.5
  left[ok,0]=c0[ok];right[ok,0]=c1[ok]
 primary_delta=float(max(np.max(np.abs(left[:,0]-left0[:,0])),np.max(np.abs(right[:,0]-right0[:,0]))))
 A=[];B=[];direct=[];directions=[];hs=[];bs=[];pushes=[]
 for i,t in enumerate(dense):
  a,ha=lift(lock,left[i],t);b,hb=lift(lock,right[i],t);w=np.linalg.norm(b-a);h,bd=depthen(w,t,lock)
  side=lock['side'];xmid=(a[0]+b[0])/2;ymid=(a[1]+b[1])/2
  if side=='rear':axis=2;sign=-1
  elif side in ('front','neckcurl'):axis=2;sign=+1
  elif side in ('side','longside'):axis=0;sign=lock.get('longside_sign',1 if lock['source']=='head90' else -1)
  elif side=='frontside':axis=2;sign=-1
  else:axis=2;sign=+1
  n=np.zeros(3);n[axis]=sign
  # Body flank roof is visible from front; clearance is nonetheless taken toward rear.
  roof=n.copy()
  if side=='frontside':roof[2]=1
  # Ensure sampled flat backing of the paired section is on the external side of
  # actual native head/body. Lift both rails uniformly in depth only (not a silhouette warp).
  push=0.
  if side!='cowlick':
   for q in np.linspace(0,1,9):
    p=mix(a,b,q);p2=p[[j for j in range(3)if j!=axis]]
    hits=[]
    if ymid>1.40:
     hh=rays[axis].hit(p2,sign)
     if hh is not None:hits.append(hh)
    if side in ('rear','frontside')and ymid<1.45:
     hh=bodyray.hit(p2,-1)
     if hh is not None:hits.append(hh)
    if side=='longside' and ymid<1.47:
     hh=bodyside.hit(p2,sign)
     if hh is not None:hits.append(hh)
    if hits:
     outer=(max(hits)if sign>0 else min(hits))
     # Frontside outer relief faces camera, so include full relief toward retained body.
     margin=.0032+(h if side=='frontside' else bd)
     push=max(push,margin+sign*(outer-p[axis]))
   a=a+n*push;b=b+n*push
  A.append(a.tolist());B.append(b.tolist());directions.append(roof.tolist());hs.append(float(h));bs.append(float(bd));direct.append([ha,hb]);pushes.append(float(push))
 # Smooth only depth (not observed image coordinate) with a common arc-length
 # Gaussian, then extend actual measured clearance pushes along a 14 mm
 # transition. This prevents abrupt ray-hit/miss depth steps. The exact observed
 # primary rails remain unchanged; hidden depth is an editable inferred control.
 A0=np.asarray(A);B0=np.asarray(B);A1=A0.copy();B1=B0.copy()
 if lock['side']!='cowlick':
  side=lock['side'];axis=0 if side in ('side','longside') else 2
  sign=lock.get('longside_sign',1 if lock['source']=='head90' else -1) if side in ('side','longside') else (1 if side in ('front','neckcurl') else -1)
  for P in (A1,B1):P[:,axis]=gaussian_filter1d(P[:,axis],2.8,mode='nearest')
  req=[]
  for i,(a,b)in enumerate(zip(A1,B1)):
   q0=0.;y=(a[1]+b[1])/2;bd=bs[i];h=hs[i]
   for q in np.linspace(0,1,9):
    p=mix(a,b,q);p2=p[[j for j in range(3)if j!=axis]];hits=[]
    if y>1.40:
     hh=rays[axis].hit(p2,sign)
     if hh is not None:hits.append(hh)
    if side in ('rear','frontside')and y<1.45:
     hh=bodyray.hit(p2,-1)
     if hh is not None:hits.append(hh)
    if side=='longside' and y<1.47:
     hh=bodyside.hit(p2,sign)
     if hh is not None:hits.append(hh)
    if hits:
     outer=max(hits)if sign>0 else min(hits)
     margin=.0038+(h if side=='frontside' else bd)
     q0=max(q0,margin+sign*(outer-p[axis]))
   req.append(q0)
  mid=(A1+B1)/2;arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(mid,axis=0),axis=1))]
  P=np.max(np.asarray(req)[None,:]*np.exp(-((arc[:,None]-arc[None,:])/.014)**2),axis=1)
  A1[:,axis]+=sign*P;B1[:,axis]+=sign*P
 A=A1.tolist();B=B1.tolist()
 adjustment=float(max(np.max(np.linalg.norm(A1-A0,axis=1)),np.max(np.linalg.norm(B1-B0,axis=1))))
 c,nc=sample_color(lock,C)
 # Source station identities retained exactly to support adaptive row selection.
 required=[int(np.argmin(abs(dense-k)))for k in ts]
 return dict(name=lock['name'],source=lock['source'],side=lock['side'],layer=lock['layer'],stations=dense.tolist(),left=A,right=B,frontHeight=hs,backDepth=bs,sectionDirections=directions,source_required_rows=required,source_t=ts.tolist(),direct_actual_head_ray=direct,clearance_push_m=pushes,base_pigment_rgb=c,qualified_sample_count=nc,near_neck_layer=lock.get('near_neck_layer',False),outer_profile_constrained=lock.get('outer_profile_constrained',False),source_guide_rows=len(C),depth_only_smoothing_max_m=adjustment,source_primary_rail_partition_max_px=primary_delta,curl_rail_normals_max_delta_px=curl_rail_max_delta_px,curl_min_halfwidth_px=curl_min_halfwidth_px,longside_sign=lock.get('longside_sign'))
st=time.monotonic();out=[sampled(l)for l in T['locks']]
def grp(l):
 if l['side']=='rear':return ('rear',2,-1,.022)
 if l['side']=='front':return ('front',2,1,.014)
 if l['side']in ('side','longside'):
  si=l['longside_sign'] or (1 if l['source']=='head90' else -1)
  return ('side'+str(si),0,si,.018)
 return None
def section(l,y,axis):
 A=np.asarray(l['left']);B=np.asarray(l['right']);Y=(A[:,1]+B[:,1])/2
 ix=np.argsort(Y);yy=Y[ix]
 if y<yy[0]or y>yy[-1]:return None
 a=np.array([np.interp(y,yy,A[ix,c])for c in range(3)])
 b=np.array([np.interp(y,yy,B[ix,c])for c in range(3)])
 H=float(np.interp(y,yy,np.asarray(l['frontHeight'])[ix]));Bdep=float(np.interp(y,yy,np.asarray(l['backDepth'])[ix]))
 uaxis=0 if axis==2 else 2
 if a[uaxis]>b[uaxis]:a,b=b,a
 return a,b,H,Bdep
def sheet_sdepth(a,b,H,B,q,axis,sign,outer):
 uaxis=0 if axis==2 else 2
 t=(q-a[uaxis])/max(1e-8,b[uaxis]-a[uaxis]);roof=4*t*(1-t)
 return sign*((1-t)*a[axis]+t*b[axis])+(H if outer else -B)*roof
for key in ('rear','front','side1','side-1'):
 cur=[l for l in out if grp(l) is not None and grp(l)[0]==key]
 # Thin hidden root supports first, rear underneath then measured outer owner.
 cur.sort(key=lambda l:(l['layer'],l['side']=='longside',l['name']))
 prev=[]
 for l in cur:
  _,axis,sign,cap=grp(l);uaxis=0 if axis==2 else 2
  A=np.asarray(l['left']);B=np.asarray(l['right']);req=[]
  for i,(a,b)in enumerate(zip(A,B)):
   y=(a[1]+b[1])/2;u,v=(a,b)if a[uaxis]<=b[uaxis]else(b,a);q0=0.
   for old in prev:
    z=section(old,y,axis)
    if z is None:continue
    c,d,H,BD=z;lo=max(u[uaxis],c[uaxis]);hi=min(v[uaxis],d[uaxis])
    if hi-lo<.00020:continue
    for q in np.linspace(lo,hi,7):
     before=sheet_sdepth(c,d,H,BD,q,axis,sign,True)
     current=sheet_sdepth(u,v,l['frontHeight'][i],l['backDepth'][i],q,axis,sign,False)
     q0=max(q0,before+.0008-current)
   req.append(q0)
  arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff((A+B)/2,axis=0),axis=1))]
  U=np.asarray(req);P=np.max(U[None,:]*np.exp(-((arc[:,None]-arc[None,:])/.012)**2),axis=1)
  # Physical displacement bounded to avoid distorted crown/profile. Any residual
  # conflicts are retained and explicitly audited rather than forcing shifts.
  P=np.minimum(np.maximum(.90*P,gaussian_filter1d(P,2.2,mode='nearest')),cap)
  A[:,axis]+=sign*P;B[:,axis]+=sign*P
  l['left']=A.tolist();l['right']=B.tolist();l['layer_order_max_push_m']=float(P.max());l['layer_order_uncapped_max_m']=float(U.max());l['layer_order_cap_m']=cap
  prev.append(l)
for l in out:
 if 'layer_order_max_push_m'not in l:l['layer_order_max_push_m']=0.
 if l.get('outer_profile_constrained'):
  A=np.array(l['left']);B=np.array(l['right']);yy=(A[:,1]+B[:,1])/2
  req=[];allow=[]
  for i,(a,b)in enumerate(zip(A,B)):
   y=yy[i];yp=855-y/scaleBody
   backz=float((dv(np.clip(yp,dep[0,0],dep[-1,0]))[0]-843)*scaleBody)
   # Preserve absolute source outer profile except small section relief;
   # gate stronger down from scalp continuously.
   blend=smooth((1.59-y)/.13)
   goal=backz-.003+.60*l['frontHeight'][i]
   r=max(0.,goal-min(a[2],b[2]))*blend
   req.append(min(.022,r));lim=.022
   for q in np.linspace(0,1,9):
    p=mix(a,b,q);hits=[]
    if y>1.40:
     z=rays[2].hit(p[:2],-1)
     if z is not None:hits.append(z)
    if y<1.45:
     z=bodyray.hit(p[:2],-1)
     if z is not None:hits.append(z)
    if hits:lim=min(lim,min(hits)-.0042-l['backDepth'][i]-p[2])
   allow.append(max(0.,lim))
  v=np.minimum(gaussian_filter1d(np.asarray(req),2.0,mode='nearest'),allow)
  A[:,2]+=v;B[:,2]+=v;l['left']=A.tolist();l['right']=B.tolist();l['v4_source_outer_envelope_move_forward_max_m']=float(v.max())

 if l['name']=='Left crown | upper side swept ribbon':
  A=np.asarray(l['left']);B=np.asarray(l['right']);y=(A[:,1]+B[:,1])/2
  # Exact v2 native head 8 strict intersections within y1.54673..1.55042,
  # confirmed in actual native face IDs. One local +X (outward) clearance.
  delta=.006*np.exp(-((y-1.549)/.013)**2);A[:,0]+=delta;B[:,0]+=delta
  l['left']=A.tolist();l['right']=B.tolist();l['v3_local_head_clearance_max_m']=float(delta.max())

data={"lock_spatial_rails":out,"reference_definitive_hair_swatches_RGB":refswatch.tolist(),"median_RGB":pigment.tolist(),"source_depth_scope":"Secondary actual silhouette same-height smooth envelope (not per-lock calibrated correspondence); actual carrier head and body direct outward rays protect backing; unsupported depth inferred.","source_control_sha256":hashlib.sha256((D/'run/source-traced-rails-v4c.json').read_bytes()).hexdigest(),"actual_carrier_sha256":hashlib.sha256(Path(__import__('os').path.expandvars('${ANIMAKE_WILLOW_REAR_RETURN_WORK}/candidate.glb')).read_bytes()).hexdigest(),"elapsed_seconds":time.monotonic()-st}
(D/'run/spatial-rails-v4c.json').write_text(json.dumps(data,separators=(',',':')))
print('paired locks',len(out),'source head direct endpoint rays',sum(sum(sum(x)for x in l['direct_actual_head_ray'])for l in out),'of',sum(2*len(l['stations'])for l in out),'max depth push mm',round(1000*max(max(l['clearance_push_m'])for l in out),2),'seconds',data['elapsed_seconds'])
for l in out:print(l['name'],len(l['stations']),'support',sum(sum(x)for x in l['direct_actual_head_ray']),'push',round(max(l['clearance_push_m'])*1000,2),'rgb',l['base_pigment_rgb'])
