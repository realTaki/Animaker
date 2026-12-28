"""Actual Manju reference-authored full silhouette assembly. New geometry from
the current film-reconstructed head and manually read source proportions; no
prior role mesh. Head units are crown-to-chin then converted to meters."""
import json,struct,math,sys,hashlib,io,time
import numpy as np
from pathlib import Path
from scipy.interpolate import PchipInterpolator, CubicSpline
from PIL import Image
D=Path(sys.argv[1]); H=.273; Crown=5.90; START=time.monotonic()
def parse(p):
 b=p.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]); return j,bytearray(b[28+n:])
def acc(j,b,k):
 a=j['accessors'][k];v=j['bufferViews'][a['bufferView']];dt={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']];columns={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
 return np.frombuffer(b,dtype=dt,count=a['count']*columns,offset=v.get('byteOffset',0)+a.get('byteOffset',0)).copy().reshape(-1,columns)
headfile=Path(sys.argv[2]); j,b=parse(headfile)
def add_array(a,kind,code=5126,bounds=False):
 a=np.asarray(a,dtype={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[code])
 while len(b)%4:b.extend(b'\0')
 off=len(b);raw=a.tobytes();b.extend(raw);vi=len(j['bufferViews']);j['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(raw)));ki=len(j['accessors']);d=dict(bufferView=vi,componentType=code,count=len(a),type=kind)
 if bounds:
  d['min']=a.reshape(len(a),-1).min(0).tolist();d['max']=a.reshape(len(a),-1).max(0).tolist()
 j['accessors'].append(d);return ki
def linear(c):
 c=np.asarray(c)/255.;return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
def mat(name,hex,rough=.95):
 rgb=[int(hex[k:k+2],16) for k in (0,2,4)];mi=len(j['materials']);j['materials'].append({'name':name,'pbrMetallicRoughness':{'baseColorFactor':[*linear(rgb),1.],'metallicFactor':0.,'roughnessFactor':rough}});return mi
M={k:mat(k,v) for k,v in dict(skin='f8c9b3',navy='302e40',clothshadow='242333',collar='393649',white='dddbe1',ribbon='aa344e',ribbonDark='842c44',sock='262538',shoe='58413d',sole='2c2527',leather='684d45',hair='393440',hairLight='483e50',ahoge='3e3747').items()}
# Skin vertices and joint rest matrices, all in the same global rest frame.
bones=[]; boneMap={}
def bone(name,p,parent=None):
 k=len(bones);bones.append((name,np.array(p,dtype=float),parent));boneMap[name]=k;return k
bone('root',(0,0,0));bone('pelvis',(0,3.46,0),'root');bone('spine',(0,3.92,0),'pelvis');bone('chest',(0,4.57,0),'spine');bone('neck',(0,4.81,0),'chest');bone('head',(0,5.03,0),'neck')
for sign,key in [(-1,'R'),(1,'L')]:
 bone('upperarm.'+key,(sign*.48,4.54,.015),'chest');bone('forearm.'+key,(sign*.80,3.96,.045),'upperarm.'+key);bone('hand.'+key,(sign*1.08,3.28,.07),'forearm.'+key)
 bone('thigh.'+key,(sign*.205,3.43,0),'pelvis');bone('shin.'+key,(sign*.18,1.80,.015),'thigh.'+key);bone('foot.'+key,(sign*.18,.38,.015),'shin.'+key)
orig_nodes=list(j['scenes'][j.get('scene',0)]['nodes'])
orig_mesh_count=len(j['meshes']); skin_nodes=[];allparts=[];support_meshes=[]
def bind(p,fn):
 W=np.zeros((len(p),4),np.float32);K=np.zeros((len(p),4),np.uint16)
 for ii,row in enumerate(p):
  ws=fn(row) if callable(fn) else [(fn,1.)]; vals=[(boneMap[k],float(w)) for k,w in ws if w>1e-8];vals=sorted(vals,key=lambda x:-x[1])[:4];s=sum(w for _,w in vals)
  for zz,(k,w) in enumerate(vals):K[ii,zz]=k;W[ii,zz]=w/s
 return add_array(K,'VEC4',5123),add_array(W,'VEC4')
def norm(P,I):
 n=np.zeros_like(P);tri=P[I];nface=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
 for a in range(3):np.add.at(n,I[:,a],nface)
 n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20);return n
def oriented(P,I):
 I=np.array(I,int).reshape(-1,3);tri=P[I]
 if np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()<0:I=I[:,::-1].copy()
 return I
headp=None
for ni in orig_nodes:
 node=j['nodes'][ni]; me=j['meshes'][node['mesh']]
 for pp in me['primitives']:
  at=pp['attributes'];p=acc(j,b,at['POSITION']).astype(float)
  if me['name']=='head':headp=p.copy()
  q=p.copy();q[:,1]+=Crown
  at['POSITION']=add_array(q*H,'VEC3',bounds=True)
  def headweight(v):
   t=np.clip((v[1]-(Crown-1.11))/.18,0,1);t=t*t*(3-2*t)
   return [('head',t),('neck',1-t)] if me['name']=='head' else [('head',1)]
  at['JOINTS_0'],at['WEIGHTS_0']=bind(q,headweight);skin_nodes.append(ni)
  I=acc(j,b,pp['indices']).reshape(-1,3);allparts.append((me['name'],len(q),len(I)))
assert headp is not None
# Record original source-derived head depth and radial rows, no role output read.
raw=[(float(-y),*q.min(0)[[0,2]],*q.max(0)[[0,2]]) for y in np.linspace(-.76,-.035,32) if len(q:=headp[np.abs(headp[:,1]-y)<.022])]
np.save(D/'actual-head-sections.npy',np.array(raw))
# Actual measured scalp ellipse rows, fitted from actual generated head (earless shape outside front area); preserve cap shape and extend hair from it.
hh=np.array([r[0] for r in raw]);rx=np.array([(r[3]-r[1])/2 for r in raw]);f=np.array([r[4] for r in raw]);bk=np.array([r[2] for r in raw]);
order=np.argsort(hh);hh,rx,f,bk=[v[order] for v in (hh,rx,f,bk)]
# high row samples are affected by actual scalp only; avoid ears at low stations; extrapolate away from scalp.
def sc(h):
 h=np.clip(h,hh[0],hh[-1]);return np.interp(h,hh,rx),np.interp(h,hh,f),np.interp(h,hh,bk)
# Correct the ellipse's angular support where source-derived head protrudes;
# keep the crown profile and use a fixed world-space margin, not a view warp.
def actual_support(h,theta,cz):
 if not .035<=h<=.55:return 0.
 pts=headp[np.abs(headp[:,1]+h)<.022]
 if not len(pts):return 0.
 x,z=pts[:,0],pts[:,2]-cz
 a=np.arctan2(x,z);d=np.abs(np.angle(np.exp(1j*(a-theta))))
 ok=d<np.radians(6)
 return float(np.max(np.hypot(x[ok],z[ok]))) if np.any(ok) else 0.

# Geometry API: normalized units, UV per vertex, authored part and optional color field.
def mesh(name,P,I,mi,weights,uv=None,color=None,flip=True):
 P=np.array(P,float);I=np.array(I,int).reshape(-1,3)
 if flip:I=oriented(P,I)
 assert np.isfinite(P).all() and I.max()<len(P)
 at={'POSITION':add_array(P*H,'VEC3',bounds=True),'NORMAL':add_array(norm(P,I),'VEC3')}
 at['JOINTS_0'],at['WEIGHTS_0']=bind(P,weights)
 if uv is None:uv=np.c_[np.mod(np.arctan2(P[:,0],P[:,2])/(2*np.pi),1),np.clip(P[:,1]/Crown,0,1)]
 at['TEXCOORD_0']=add_array(uv,'VEC2')
 if color is not None:at['COLOR_0']=add_array(color,'VEC3')
 m=len(j['meshes']);j['meshes'].append({'name':name,'primitives':[{'attributes':at,'indices':add_array(I.reshape(-1),'SCALAR',5125),'material':mi}]})
 node=len(j['nodes']);j['nodes'].append({'name':name,'mesh':m});skin_nodes.append(node);allparts.append((name,len(P),len(I)))
 if name.startswith(('sailor-blouse.woven-body','blouse.sleeve.','skin.upper-torso-neck')):support_meshes.append(P[I])
 return P,I
# Closed loft, no collapsed ring: positive radii and pole caps. Carries true metric local rings.
def loft(name,rows,mi,weights,n=16,vertical=False):
 centers=np.array([r[:3] for r in rows],float); radii=np.array([r[3:] for r in rows],float)
 Ps=[];UV=[]
 for k,(c,(r,s)) in enumerate(zip(centers,radii)):
  if vertical:u,v=np.array([1,0,0]),np.array([0,0,1])
  else:
   tangent=centers[min(k+1,len(rows)-1)]-centers[max(k-1,0)];tangent/=np.linalg.norm(tangent)
   v=np.array([0.,0.,1.]);v-=tangent*(v@tangent);v/=np.linalg.norm(v);u=np.cross(v,tangent);u/=np.linalg.norm(u)
  for q in range(n):
   a=2*np.pi*q/n;Ps.append(c+u*r*np.sin(a)+v*s*np.cos(a));UV.append((q/n,k/(len(rows)-1)))
 I=[]
 for i in range(len(rows)-1):
  for k in range(n):
   a=i*n+k;bb=i*n+(k+1)%n;c=a+n;d=bb+n;I.extend([[a,bb,c],[bb,d,c]])
 Ps.extend([centers[0],centers[-1]]);UV.extend([[.5,0],[.5,1]]);first=len(Ps)-2
 for q in range(n):I.extend([[first,(q+1)%n,q],[first+1,(len(rows)-1)*n+q,(len(rows)-1)*n+(q+1)%n]])
 return mesh(name,Ps,I,mi,weights,UV)
# Topology stations use body-sheet measured landmarks: shoulder, waist, pleat hem, knees, sock top and sole.
# Torso under the neckline, skin only where it can be visibly exposed; connected garment separately.
def spineweight(v):
 y=v[1];a=np.clip((y-3.55)/.65,0,1);c=np.clip((y-4.06)/.53,0,1);return [('pelvis',1-a),('spine',a*(1-c)),('chest',a*c)]
loft('skin.upper-torso-neck',[(0,4.36,0,.43,.20),(0,4.54,0,.45,.20),(0,4.68,0,.32,.17),(0,4.78,-.01,.19,.135),(0,4.91,-.01,.16,.128),(0,4.99,-.01,.16,.127)],M['skin'],lambda v:[('chest',np.clip((4.94-v[1])/.16,0,1)),('neck',np.clip((v[1]-4.78)/.16,0,1))],24,True)
# Uniform body measured side fullness and slightly flared waist.
torso=[(0,3.53,-.005,.45,.222),(0,3.61,0,.45,.23),(0,3.82,.005,.43,.25),(0,4.03,.005,.45,.261),(0,4.24,0,.48,.255),(0,4.43,0,.50,.22),(0,4.58,-.005,.49,.18),(0,4.68,-.015,.36,.155),(0,4.75,-.025,.23,.124)]
loft('sailor-blouse.woven-body',torso,M['navy'],spineweight,32,True)
# Sleeve balloon and rolled cuff; same joints across body, sleeve, hands.
for s,key in [(-1,'R'),(1,'L')]:
 def armweight(v,key=key):
  y=v[1];a=np.clip((4.15-y)/.34,0,1);b0=np.clip((3.45-y)/.22,0,1)
  return [('upperarm.'+key,1-a),('forearm.'+key,a*(1-b0)),('hand.'+key,a*b0)]
 arm=[(s*.43,4.61,0,.15,.165),(s*.55,4.49,.006,.19,.18),(s*.64,4.32,.012,.20,.19),(s*.76,4.08,.03,.185,.17),(s*.83,3.95,.044,.20,.18),(s*.91,3.75,.05,.184,.17),(s*1.035,3.53,.055,.17,.15),(s*1.09,3.39,.065,.105,.11)]
 loft('blouse.sleeve.'+key,arm,M['navy'],armweight,20)
 a=np.array(arm[-1][:3]);b0=np.array([s*1.13,3.29,.07]);cv=lambda t,r,d:[*(a+(b0-a)*t),r,d]
 loft('sleeve.cuff.'+key,[cv(0,.112,.119),cv(.12,.114,.12),cv(.93,.104,.112),cv(1,.104,.111)],M['collar'],armweight,18)
 for n,t in enumerate((.34,.68)):
  loft('sleeve.cuff-stripe.'+key+str(n),[cv(t,.116,.123),cv(t+.105,.116,.123)],M['white'],armweight,18)
 palm=[(s*1.12,3.29,.07,.070,.048),(s*1.17,3.21,.083,.091,.049),(s*1.23,3.11,.10,.088,.043),(s*1.27,3.055,.102,.060,.036)]
 loft('hand.palm.'+key,palm,M['skin'],'hand.'+key,16)
 # Fan from actual falling A-pose hand; four separate thin tapered finger chains.
 for f0 in range(4):
  base=np.array([s*(1.24+.024*f0),3.09-.027*f0,.085+(.008*f0)])
  direction=np.array([s*(.39+.095*f0),-.86+.08*f0,.04]);direction/=np.linalg.norm(direction)
  L=[.177,.201,.20,.158][f0];r=[.020,.023,.022,.018][f0]
  loft('hand.digit.'+key+str(f0),[[*(base+direction*L*t),r*w,r*.75*w] for t,w in [(0,.95),(.25,1),(.55,.88),(.87,.72),(1,.38)]],M['skin'],'hand.'+key,8)
 loft('hand.thumb.'+key,[(s*1.15,3.20,.118,.035,.03),(s*1.23,3.19,.14,.031,.028),(s*1.32,3.14,.147,.023,.021),(s*1.34,3.09,.13,.015,.015)],M['skin'],'hand.'+key,10)
# Small front bib cut-on panel and sailor collar as true 3D mirrored curved rails.
TY=np.array([r[1] for r in torso]);TR=np.array([r[3] for r in torso]);TZ=np.array([r[4] for r in torso]);TC=np.array([r[2] for r in torso])
ST=np.concatenate(support_meshes,axis=0);a0=ST[:,0,:2];b0=ST[:,1,:2]-a0;c0=ST[:,2,:2]-a0;det=b0[:,0]*c0[:,1]-b0[:,1]*c0[:,0]
valid=np.abs(det)>1e-10
def torsoz(x,y,side=1,gap=.018):
 # Bind the draped panel to the actual constructed garment/sleeve triangle
 # surface in the shared XY chart. This is per-point physical depth, not
 # the old approximate elliptical profile. A fixed small layer gap follows the host.
 q=np.array([x,y])-a0;d=np.where(valid,det,1.)
 u=(q[:,0]*c0[:,1]-q[:,1]*c0[:,0])/d
 v=(b0[:,0]*q[:,1]-b0[:,1]*q[:,0])/d
 ok=valid&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)
 if np.any(ok):
  z=ST[ok,0,2]+u[ok]*(ST[ok,1,2]-ST[ok,0,2])+v[ok]*(ST[ok,2,2]-ST[ok,0,2])
  return float(side*np.max(side*z)+side*gap)
 r=np.interp(y,TY,TR);depth=np.interp(y,TY,TZ);c=np.interp(y,TY,TC)
 return c+side*(depth*np.sqrt(max(.07,1-(x/r)**2))+gap)
def patch(name,left,right,mi,weights,side=1,n=20,gap=.018):
 left=np.asarray(left,float);right=np.asarray(right,float)
 # ordered outlines of physical draped ribbon width. PCHIP avoids overshoot.
 u=np.linspace(0,1,n); t=np.linspace(0,1,len(left));L=PchipInterpolator(t,left,axis=0)(u);R=PchipInterpolator(t,right,axis=0)(u)
 P=[];UV=[];I=[]
 for i,(a,c) in enumerate(zip(L,R)):
  for k in range(5):
   w=k/4;x,y=a*(1-w)+c*w;P.append([x,y,torsoz(x,y,side,gap)]);UV.append([w,u[i]])
 for i in range(n-1):
  for k in range(4):
   a=i*5+k;I.extend([[a,a+5,a+1],[a+1,a+5,a+6]])
 P=np.array(P);I=np.array(I);tri=P[I];ns=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);I=I if ns[:,2].mean()*side>0 else I[:,::-1]
 j['materials'][mi]['doubleSided']=True
 return mesh(name,P,I,mi,weights,UV,flip=False)
for s,key in [(-1,'R'),(1,'L')]:
 outer=np.array([[s*.21,4.76],[s*.43,4.64],[s*.54,4.52],[s*.38,4.43],[s*.20,4.30],[0,4.18]])
 inner=np.array([[s*.16,4.78],[s*.24,4.65],[s*.28,4.53],[s*.18,4.41],[s*.085,4.31],[s*.018,4.22]])
 patch('sailor-collar.front.'+key,outer,inner,M['collar'],spineweight,gap=.009)
 for k,w in enumerate((.15,.36)):
  patch('sailor-collar.stripe.'+key+str(k),outer*(1-w)+inner*w,outer*(1-w-.085)+inner*(w+.085),M['white'],spineweight,gap=.014)
# The source shows independent inner sailor bib at the base of the open
# neckline, with two broad parallel top stripes, not a large bare rectangle.
def bibpatch(name,y0,y1,mi,gap=.062):
 xs=np.linspace(-.24,.24,13);P=[];U=[];I=[]
 for k,(x) in enumerate(xs):
  arch=.045*(1-(x/.24)**2)
  for q,y in enumerate([y0+arch,y1+arch]):
   z=torsoz(x,y,1,gap);P.append((x,y,z));U.append([k/12,q])
 for k in range(len(xs)-1):
  i=2*k;I.extend([[i,i+2,i+1],[i+1,i+2,i+3]])
 return mesh(name,P,I,mi,spineweight,U,flip=False)
bibpatch('sailor-collar.inner-bib',4.26,4.56,M['collar'],.010)
bibpatch('sailor-collar.bib-stripe-top',4.529,4.545,M['white'],.015)
bibpatch('sailor-collar.bib-stripe-lower',4.49,4.506,M['white'],.015)
# Back quadrilateral is distinct draping panel, not a texture line.
left=[[-.44,4.64],[-.49,4.54],[-.48,4.43],[-.43,4.28]]
right=[[.44,4.64],[.49,4.54],[.48,4.43],[.43,4.28]]
patch('sailor-collar.back',left,right,M['collar'],spineweight,-1,gap=.009)
for yy in (4.32,4.38):patch('sailor-back.hem-stripe.'+str(yy),[[-.43,yy],[-.18,yy],[.18,yy],[.43,yy]],[[-.43,yy+.014],[-.18,yy+.014],[.18,yy+.014],[.43,yy+.014]],M['white'],spineweight,-1,gap=.014)
# Front bow: folded draped panels plus distinct knot and hanging tails.
def folded_leaf(name,points,mi,weight):
 # rows [centerX,Y,Z,halfWidth,depth] oriented in front plane
 return loft(name,points,mi,weight,10,True)
for s,key in [(-1,'R'),(1,'L')]:
 folded_leaf('neckerchief.wing.'+key,[(s*.35,4.37,.245,.045,.023),(s*.26,4.27,.288,.092,.034),(s*.12,4.20,.313,.082,.026),(s*.027,4.18,.312,.024,.016)],M['ribbon'],spineweight)
 folded_leaf('neckerchief.tail.'+key,[(s*.040,4.16,.314,.045,.015),(s*.060,4.04,.320,.092,.025),(s*.081,3.90,.301,.084,.021),(s*.10,3.76,.271,.043,.016),(s*.12,3.57,.251,.008,.006)],M['ribbon' if s<0 else 'ribbonDark'],spineweight)
loft('neckerchief.knot',[(0,4.23,.321,.048,.025),(0,4.19,.338,.060,.033),(0,4.12,.323,.045,.02)],M['ribbonDark'],spineweight,14,True)
# Actual 24 folded pleats. Top/hem physical wall, not flat cards and not printable-solid claim.
P=[];U=[];I=[];n=96
stations=[(3.57,.435,.233,.003),(3.51,.45,.248,.006),(3.33,.48,.275,.025),(3.02,.52,.31,.040),(2.70,.55,.337,.047),(2.55,.575,.352,.05)]
for inner in [False,True]:
 for rr,(y,r,dep,fold) in enumerate(stations):
  for ii in range(n):
   ang=2*np.pi*ii/n;f0=[.95,-.65,-1,.26][ii%4];off=fold*f0-(.014 if inner else 0)
   # Slight irregular drape from source, same continuous folds down length.
   P.append([(r+off)*np.sin(ang),y+.012*np.cos(ang*3)*rr/5,(dep+off*.68)*np.cos(ang)])
   U.append([ii/n,rr/5])
L=len(stations)*n
for inner in [0,1]:
 off=inner*L
 for rr in range(len(stations)-1):
  for ii in range(n):
   a=off+rr*n+ii;v=off+rr*n+(ii+1)%n;c=a+n;dd=v+n;I.extend([[a,v,c],[v,dd,c]] if not inner else [[a,c,v],[v,c,dd]])
for r in [0,len(stations)-1]:
 for ii in range(n):
  a=r*n+ii;v=r*n+(ii+1)%n;c=a+L;dd=v+L;I.extend([[a,c,v],[v,c,dd]] if r==0 else [[a,v,c],[v,dd,c]])
mesh('skirt.24-pleats.thick-hem',P,I,M['navy'],'pelvis',U)
loft('skirt.waistband',[(0,3.58,0,.451,.248),(0,3.49,0,.466,.263)],M['clothshadow'],'pelvis',32,True)
# Actual legs and knee socks. Blend weights through leg stations; shoe shape follows measured heel/sole.
for s,key in [(-1,'R'),(1,'L')]:
 def legweight(v,key=key):
  y=v[1];a=np.clip((1.99-y)/.36,0,1);c=np.clip((.47-y)/.20,0,1);return [('thigh.'+key,1-a),('shin.'+key,a*(1-c)),('foot.'+key,a*c)]
 skin=[(s*.216,3.15,0,.175,.18),(s*.22,2.74,.004,.161,.162),(s*.211,2.43,.008,.159,.150),(s*.195,2.12,.012,.143,.138),(s*.184,1.89,.025,.123,.131),(s*.182,1.79,.024,.121,.12),(s*.18,1.58,.014,.121,.122),(s*.18,1.47,.008,.133,.134)]
 loft('leg.skin.'+key,skin,M['skin'],legweight,24,True)
 leg=[(s*.18,1.48,.008,.137,.138),(s*.18,1.40,.003,.154,.147),(s*.178,1.19,-.005,.146,.148),(s*.178,.94,-.012,.12,.127),(s*.18,.68,-.008,.092,.106),(s*.18,.43,.005,.077,.088),(s*.18,.37,.015,.079,.096)]
 loft('leg.knee-sock.'+key,leg,M['sock'],legweight,24,True)
 loft('sock.top-band.'+key,[(s*.18,1.485,.008,.139,.140),(s*.18,1.45,.006,.143,.144)],M['clothshadow'],legweight,24,True)
 # Shoes actual sole rings and vamp, front projects forward; layers kept semantically editable.
 shoe=[(s*.18,.075,.123,.132,.232),(s*.18,.10,.122,.137,.236),(s*.18,.16,.112,.139,.227),(s*.18,.22,.09,.129,.21),(s*.18,.28,.043,.112,.154),(s*.18,.34,.005,.090,.11),(s*.18,.40,.005,.082,.10)]
 loft('loafer.upper.'+key,shoe,M['shoe'],'foot.'+key,24,True)
 loft('loafer.sole.'+key,[(s*.18,.04,.123,.13,.242),(s*.18,.07,.123,.134,.244),(s*.18,.10,.123,.132,.239)],M['sole'],'foot.'+key,24,True)
 loft('loafer.vamp-strap.'+key,[(s*.18,.236,.119,.13,.17),(s*.18,.258,.105,.126,.16)],M['leather'],'foot.'+key,24,True)
# Source-guided independent hair panels. Each editable sheet has 2 surfaces, a thin
# edge wall and real taper. Use actual head row envelope for scalp fit; shaped tips
# based on the four-view hair source. Never emit a whole-head hair dome.
# Hair UV/stations kept meaningful. Vertex colors encode the actual dark/pink interior.
white=mat('hair.painted-vertex-pigment','ffffff')
hairguides=[]
def panel(name,rows,pink=0,nt=20,nw=9,under=False):
 # rows [depth below crown, center theta deg, angular half-width deg, lateral radius override or -1, front z extent override or -9, back extent override or -9].
 arr=np.asarray(rows,float).copy()
 # Resolve the per-station source-envelope placeholders BEFORE interpolation.
 # A sentinel is not a depth control and must not pass into a cubic.
 for q in arr:
  r,f0,b0=sc(max(.035,q[0]))
  if q[3]<0:q[3]=r
  if q[4]<-8:q[4]=f0
  if q[5]<-8:q[5]=b0
 t=np.linspace(0,1,len(arr));S=PchipInterpolator(t,arr,axis=0)(np.linspace(0,1,nt));P=[];U=[];C=[];I=[]
 for inside in (0,1):
  for i,(h,ang,w,xr0,zf0,zb0) in enumerate(S):
   r,zf,zb=sc(max(.035,h))
   if xr0>=0:r=xr0
   if zf0>-8:zf=zf0
   if zb0>-8:zb=zb0
   cz=(zf+zb)/2;rz=(zf-zb)/2
   # Outer dome leaf elevation over actual scalp, with independent crest. At tip plan shrinks width to .5°; retain thickness.
   for k in range(nw):
    v=2*k/(nw-1)-1;a=np.radians(ang+w*v);raise_= .028+.014*(1-v*v)-inside*.014
    pr=(r+raise_);pd=(rz+raise_)
    dx=pr*np.sin(a);dz=pd*np.cos(a)
    rad=math.hypot(dx,dz);axis=math.atan2(dx,dz)
    support=actual_support(h,axis,cz)+.011+(1-inside)*.014
    factor=max(1.,support/max(rad,1e-7))
    x=dx*factor;z=cz+dz*factor;y=Crown-h
    P.append([x,y,z]);U.append([(v+1)/2,i/(nt-1)])
    shade= .88+.12*(1-v*v)+.045*np.sin(v*5+i*.25)
    rgb=np.array([62,56,71],float)*shade
    if inside and pink:rgb=np.array([181,93,118])*(.93+.07*(1-v*v))
    if pink and i>nt*.72:
     a0=1. if inside else np.clip((i/(nt-1)-.76)*5.6,0,1)*pink
     rgb=rgb*(1-a0)+np.array([206,112,137])*a0
    if under:rgb=np.array([185,99,125])*(.9+.1*(1-v*v))
    C.append(linear(np.clip(rgb,0,255)))
 count=nt*nw
 for inside in (0,1):
  off=inside*count
  for i in range(nt-1):
   for k in range(nw-1):
    a=off+i*nw+k;bb=a+1;c=a+nw;d=c+1;I.extend([[a,c,bb],[bb,c,d]] if not inside else [[a,bb,c],[bb,d,c]])
 # Join two actual layers around four ordered boundary rails.
 loop=[*range(nw),*[i*nw+nw-1 for i in range(1,nt)],*range(count-2,count-nw-1,-1),*[i*nw for i in range(nt-2,0,-1)]]
 for a,bb in zip(loop,loop[1:]+loop[:1]):I.extend([[a,bb,a+count],[bb,bb+count,a+count]])
 hairguides.append(dict(name=name,stations=rows,thickness=.014))
 return mesh(name,P,I,white,'head',U,C)
# 6 front fringes at actual eyebrow/lash height. Angular sectors meet atop the crown,
# sweep left/right across the forehead then taper rather than hang as cylinders.
for ii,(angle,tip,end) in enumerate([(-72,-75,.49),(-46,-52,.57),(-21,-17,.61),(8,1,.63),(35,32,.57),(62,69,.49)]):
 # Manju scalp crown above y0; first radii explicitly small, overlap root seam.
 panel('hair.fringe.%02d'%ii,[(-.047,angle,13.8,.075,.05,-.03),(-.014,angle,13.8,.18,.21,-.13),(.11,angle,14.5,-1,-9,-9),(.29,angle+1,14.3,-1,-9,-9),(.40,(angle+tip)/2,12.5,-1,-9,-9),(end-.045,tip-2,5.5,-1,-9,-9),(end,tip,.6,-1,-9,-9)],pink=0,nt=20,nw=9)
# 8 crown-to-back layers, independent long tapered sheets, with dark outer/pink inside and lower tips.
for ii,theta in enumerate([89,115,142,167,193,218,244,271]):
 sign=1 if theta<180 else -1
 tiptheta=theta+(-1 if theta<180 else 1)*10
 end=[1.64,1.93,2.06,2.17,2.09,2.02,1.91,1.64][ii]
 panel('hair.rear.%02d'%ii,[(-.050,theta,13.6,.077,.045,-.037),(-.015,theta,13.8,.19,.175,-.175),(.13,theta,14.3,-1,-9,-9),(.34,theta,14.5,-1,-9,-9),(.62,theta,15,.46,.405,-.455),(.96,theta,14.5,.46,.25,-.475),(1.30,theta+sign*2,13,.47,.14,-.50),(min(1.55,end-.16),theta+sign*3,10,.50,.1,-.46),(end-.09,tiptheta,5.5,.51,.05,-.46),(end,tiptheta,.7,.54,.08,-.45)],pink=.85,nt=27,nw=9)
# Real lower pink inner clumps visible between dark outer leaves in
# the supplied rear/oblique views. They are independent brushable sheets,
# only below the ear/nape, and separated behind the host outer leaves.
for ix,theta in enumerate([128,154,180,206,232]):
 end=[1.84,2.04,2.08,2.04,1.84][ix]
 panel('hair.inner-pink.%02d'%ix,[(.91,theta,9,.38,.16,-.405),(1.18,theta,12.5,.42,.14,-.414),(1.44,theta,12.5,.46,.10,-.415),(end-.10,theta+(-4 if theta<180 else 4),6,.48,.09,-.42),(end,theta,.6,.49,.09,-.44)],pink=1,under=True,nt=18,nw=7)
# Side lock sheets wrap outside ear and follow visible face; no cap. Long curtain ends curve inward on chest.
for s,key in [(-1,'R'),(1,'L')]:
 theta=s*77
 panel('hair.temple.long.'+key,[(.08,theta,5.5,-1,-9,-9),(.27,theta,7.5,-1,-9,-9),(.51,theta,10,.455,.39,-.40),(.80,theta,10,.47,.35,-.37),(1.10,theta-10*s,13,.455,.33,-.30),(1.35,theta-20*s,11,.48,.37,-.24),(1.58,theta-32*s,7,.43,.42,-.24),(1.68,theta-40*s,.7,.44,.45,-.24)],pink=.55,nt=23,nw=9)
# Actual independently edited, curved shared-library locks. Their widened initial
# sections failed the library's facet-fold guard; the final source curve uses a
# thinner section (same actual anchor trajectory).
for g in json.loads((D/'source-curl-geometry.json').read_text()):
 P=np.asarray(g['vertices'],float);U=np.asarray(g['uv'],float).reshape(-1,2)
 col=np.stack([linear(np.array([62,56,71])*(.9+.1*math.sin(math.pi*u[0]))) for u in U])
 mesh(g['name'],P,g['indices'],white,'head',U,col)
 hairguides.append({'name':g['name'],'points':g['points'],'profile':g['profile'],'tool':'base/neutral-study/swept-ribbon.mjs taperedLockData'})
# The source ahoge is a tapered rising hook. Independent closed crescent-like loft.
loft('hair.ahoge',[(.055,Crown+.025,.005,.047,.025),(-.035,Crown+.13,-.005,.036,.026),(-.055,Crown+.207,-.005,.025,.018),(-.015,Crown+.236,.002,.018,.013),(.069,Crown+.216,.018,.012,.009),(.124,Crown+.143,.04,.003,.004)],M['ahoge'],'head',10)
# Native skin joints; head/feature P and UV are directly from freshly generated head.
J0=len(j['nodes'])
for k,(name,p,parent) in enumerate(bones):
 local=p-(bones[boneMap[parent]][1] if parent else 0)
 j['nodes'].append({'name':name,'translation':(local*H).tolist()})
for k,(_,p,parent) in enumerate(bones):
 if parent:j['nodes'][J0+boneMap[parent]].setdefault('children',[]).append(J0+k)
IB=[]
for _,p,parent in bones:
 mat0=np.eye(4);mat0[:3,3]=-p*H;IB.append(mat0.T.reshape(-1))
j['skins']=[{'name':'Manju.shared-editable-skeleton','inverseBindMatrices':add_array(IB,'MAT4'),'joints':list(range(J0,J0+len(bones))),'skeleton':J0}]
for n in skin_nodes:j['nodes'][n]['skin']=0
j['scenes']=[{'name':'Manju rebuilt','nodes':skin_nodes+[J0]}];j['scene']=0
def quat(axis,angle):
 a=np.radians(angle)/2;v=np.zeros(4);v[axis]=np.sin(a);v[3]=np.cos(a);return v
def clip(name,changes):
 t=add_array(np.array([0,.5,1],np.float32),'SCALAR',bounds=True);sl=[];ch=[]
 for bn,axis,angle in changes:
  a=add_array([quat(axis,0),quat(axis,angle),quat(axis,0)],'VEC4')
  ch.append({'sampler':len(sl),'target':{'node':J0+boneMap[bn],'path':'rotation'}});sl.append({'input':t,'output':a,'interpolation':'LINEAR'})
 return {'name':name,'samplers':sl,'channels':ch}
j['animations']=[clip('Look right and return',[('head',1,15)]),clip('Gentle wave and return',[('upperarm.L',2,14),('forearm.L',2,30),('hand.L',1,9)]),clip('Step in place and return',[('thigh.R',0,9),('shin.R',0,-14),('foot.R',0,5),('thigh.L',0,-5)])]
j['asset']['generator']='Animake genuine Manju reference rebuild: film carrier + independent authored semantic components'
j['buffers'][0]['byteLength']=len(b)
while len(b)%4:b.extend(b'\0')
j['buffers'][0]['byteLength']=len(b)
js=json.dumps(j,separators=(',',':')).encode();js+=b' '*((-len(js))%4)
out=D/'manju-rebuild.glb';out.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(b))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(b),b'BIN\0')+bytes(b))
(D/'hair-guides.json').write_text(json.dumps(hairguides,indent=2))
(D/'assembly-receipt.json').write_text(json.dumps({'head':str(headfile),'headSHA256':hashlib.sha256(headfile.read_bytes()).hexdigest(),'GLBSHA256':hashlib.sha256(out.read_bytes()).hexdigest(),'parts':allparts,'V':sum(p[1] for p in allparts),'T':sum(p[2] for p in allparts),'joints':[x[0] for x in bones],'animations':[a['name'] for a in j['animations']],'seconds':time.monotonic()-START,'dimensionsUnits':'m, +Y up,+Z front, H=.273m'},indent=2))
print('OUT',out, 'T',sum(p[2] for p in allparts), 'parts',len(allparts))
