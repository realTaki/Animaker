"""Source-observed Manju named lock layout. Actual source crown supports from
same fixed source registration, manually observed screen rail landmarks, inferred
hidden depth and true fitted head surface ray support. No fitted native hair."""
from pathlib import Path
import json,math,time,hashlib
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
D=Path(__file__).parent
T0=time.monotonic()
H=1.66888; px=(1197-65)/H; cy=1.6798; x0=360.5
def fw(x,y,z):return np.array([(x-x0)/px,cy-(y-65)/px,z],float)
def unit(v):return v/max(np.linalg.norm(v),1e-12)
r=np.load(D/'head-support-v2.npz');P,F=r['P'],r['F'];tri=P[F]
# Exact slice segments from actual native current head triangles. A querying
# horizontal ray returns observed carrier surface, not source hidden truth.
def slice_segments(y):
 t=tri;pts=[];own=[]
 for a,b in [(0,1),(1,2),(2,0)]:
  x,z=t[:,a],t[:,b]; ok=(x[:,1]-y)*(z[:,1]-y)<0
  ii=np.flatnonzero(ok); q=x[ok]+((y-x[ok,1])/(z[ok,1]-x[ok,1]))[:,None]*(z[ok]-x[ok])
  pts+=list(q[:,[0,2]]);own+=list(ii)
 out={}
 for i,p in zip(own,pts):out.setdefault(int(i),[]).append(p)
 return np.array([v for v in out.values()if len(v)==2])
cache={}
def seg(y):
 k=round(float(y),8)
 if k not in cache:cache[k]=slice_segments(k)
 return cache[k]
def support(y,theta):
 g=seg(y)
 if not len(g):return 0.
 d=np.array([math.sin(theta),math.cos(theta)]); a=g[:,0];v=g[:,1]-a
 # d*r = a+v*t => cross with v
 cross=lambda x,z:x[...,0]*z[...,1]-x[...,1]*z[...,0]
 den=cross(d,v);num=cross(a,v);s=np.divide(num,den,out=np.full_like(num,-1),where=abs(den)>1e-12)
 t=np.divide(cross(a,d),den,out=np.full_like(num,-1),where=abs(den)>1e-12)
 ok=(s>0)&(t>=-1e-8)&(t<=1+1e-8)
 return float(max(s[ok],default=0))
def front_surface(x,y):
 s=seg(y)
 if not len(s):return None
 a,b=s[:,0],s[:,1];d=b[:,0]-a[:,0];q=np.divide(x-a[:,0],d,out=np.full(len(a),-2.),where=abs(d)>1e-10)
 good=(q>=0)&(q<=1)
 return float(max(a[good,1]+q[good]*(b[good,1]-a[good,1]),default=-1))if good.any()else None
# Source observed true dark crown outer supports from f0 and f85. Hair layer
# width derived from actual images; profile yaw approximate, source face left.
imgs={i:np.array(Image.open(D/f'source-film-f{i}.png').convert('RGB')) for i in [0,43,65,85,130,195,217]}
ens=[]
for y in [88,95,100,110,125,140,155,170,180,195,215]:
 row=[]
 for f in [0,85]:
  im=imgs[f];mk=im[y,220:520].max(1)<158;xx=np.where(mk)[0]+220
  row.append([int(xx.min()),int(xx.max())]if len(xx)>2 else [360,360])
 ens.append({'rawY':y,'frontDarkExtentX':row[0],'nearProfileDarkExtentX':row[1]})
# Source observed approximate envelope; z center from f85 silhouette mid,
# smoothed to one gauge, not per-view fitting. Source crown f0 at raw90.
yr=np.array([88,95,100,110,125,140,155,170,180,195,215]);rx=np.array([0,.042,.068,.089,.109,.124,.135,.140,.140,.143,.146]);rz=np.array([0,.047,.069,.090,.112,.124,.132,.135,.136,.135,.129])
cx=np.array([.005,.005,.005,.004,.003,.002,.001,.0,.0,.0,.0]);cz=np.array([-.005,-.005,-.004,-.003,-.003,-.003,-.004,-.004,-.004,-.004,-.004])
fRx=PchipInterpolator(yr,rx);fRz=PchipInterpolator(yr,rz);fcX=PchipInterpolator(yr,cx);fcZ=PchipInterpolator(yr,cz)
def crown_point(rawY,theta):
 theta=math.radians(theta)
 if rawY==88:return fw(363.9,rawY,-.005)
 y=fw(x0,rawY,0)[1]
 x=fcX(rawY)+fRx(rawY)*math.sin(theta);z=fcZ(rawY)+fRz(rawY)*math.cos(theta)
 v=np.array([x,z]);l=np.linalg.norm(v);a=math.atan2(x,z);sup=support(y,a)
 if sup and l<sup+.0043:v*=((sup+.0043)/l)
 return np.array([v[0],y,v[1]])
# Above common release all true adjacent side rails coincide exactly.
crownY=np.array([88,91,95,100,105,110,117,125,132,140,148,155],float)
E=np.r_[-90,-65,-40,-15,10,35,60,90,112.5,135,157.5,180,202.5,225,247.5,270]
assert len(E)==16
locks=[]
def crown_prefix(lo,hi):
 A=np.array([crown_point(y,lo)for y in crownY]);B=np.array([crown_point(y,hi)for y in crownY])
 # Normalize final +270 to original -90 exactly rather than floating point sine noise.
 if hi==270:B=np.array([crown_point(y,-90)for y in crownY])
 C=(A+B)/2;theta=(lo+hi)*np.pi/360
 N=[];h=[];dep=[]
 for k,y in enumerate(crownY):
  if k==0:N.append([0,1,0]);h.append(0.);dep.append(0.);continue
  radial=np.array([np.sin(theta),.27 if y<125 else .07,np.cos(theta)])
  N.append(unit(radial))
  mid=crown_point(y,(lo+hi)/2);w=np.linalg.norm(B[k]-A[k])
  # Camber rises toward the observed angular envelope; back thickness
  # bounded by width and actual carrier support, maintaining a broad shell.
  roof=max(.001,np.dot(mid-C[k],N[-1]))
  h.append(min(.17*w,roof+.0008))
  sup=support(C[k,1],theta); rr=np.linalg.norm(C[k,[0,2]])
  dep.append(max(.0007,min(.075*w,.006,max(.0007,rr-sup-.002))))
 N[0]=N[1]
 return A,B,np.array(N),np.array(h),np.array(dep)
def interpolate_ctrl(controls,subdiv=4):
 p=np.array([c[:3]for c in controls]);w=np.array([c[3]for c in controls]);length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];t=length/length[-1]
 # measured controls and intermediate stations, fixed densest near curls
 q=np.unique(np.r_[np.linspace(0,1,max(20,subdiv*(len(controls)-1)+1)),t])
 return PchipInterpolator(t,p,axis=0)(q),np.maximum(0,PchipInterpolator(t,w)(q)),q
# Actual visible front tip and longitudinal guide pixels. z values are inferred
# from the near-profile envelope and actual adapted head front surface.
fringe=[
 ('fringe.left-outerwing',[(263,182,.053,.050),(253,216,.044,.045),(239,244,.043,.018),(231,248,.041,0)]),
 ('fringe.left-side',[(286,178,.092,.058),(291,201,.105,.047),(300,220,.108,.022),(312,225,.110,0)]),
 ('fringe.left-central',[(320,178,.125,.054),(325,198,.128,.046),(337,217,.127,.020),(351,227,.125,0)]),
 ('fringe.center-taper',[(350,175,.132,.045),(355,198,.133,.036),(362,217,.126,.018),(369,224,.120,0)]),
 ('fringe.right-central',[(383,175,.128,.044),(386,195,.130,.031),(382,209,.127,.014),(376,218,.120,0)]),
 ('fringe.right-inner',[(414,177,.102,.050),(414,198,.113,.034),(406,211,.121,.013),(397,216,.115,0)]),
 ('fringe.right-outerwing',[(445,180,.052,.058),(451,200,.045,.045),(466,211,.040,.021),(485,210,.035,0)])
]
# Actual rear silhouette endpoints inferred through f130 back x sign and source
# f0 side curls; 8 broad dark outer sheets. Curved terminal controls keep
# natural S direction rather than cylinders. Back depth from f85 silhouette.
rear=[
 ('rear.right-sidecurl',[(459,196,-.027,.066),(466,255,-.047,.071),(470,310,-.080,.073),(480,350,-.112,.070),(501,388,-.126,.051),(515,396,-.135,.037),(523,388,-.139,.019),(532,377,-.141,0)]),
 ('rear.right-wing',[(449,193,-.088,.057),(452,255,-.107,.061),(458,320,-.123,.066),(474,369,-.139,.066),(499,407,-.151,.059),(523,415,-.157,.035),(535,398,-.156,0)]),
 ('rear.right-outer',[(421,191,-.123,.064),(430,250,-.135,.064),(436,317,-.144,.068),(448,390,-.153,.060),(455,443,-.167,.044),(439,470,-.172,.022),(427,478,-.171,0)]),
 ('rear.right-center',[(389,190,-.137,.057),(389,260,-.145,.061),(396,339,-.151,.058),(411,412,-.158,.051),(385,465,-.165,.030),(366,489,-.167,0)]),
 ('rear.left-center',[(331,190,-.137,.055),(335,260,-.145,.057),(332,339,-.151,.057),(335,413,-.158,.050),(352,457,-.163,.028),(375,476,-.167,0)]),
 ('rear.left-outer',[(299,192,-.123,.063),(292,250,-.134,.067),(287,318,-.143,.068),(280,390,-.153,.059),(277,449,-.169,.039),(298,475,-.172,.021),(313,480,-.173,0)]),
 ('rear.left-wing',[(271,193,-.088,.058),(269,257,-.105,.061),(259,320,-.124,.065),(245,367,-.137,.064),(221,406,-.151,.058),(198,418,-.155,.035),(184,398,-.156,0)]),
 ('rear.left-sidecurl',[(262,196,-.027,.065),(261,255,-.048,.071),(258,310,-.080,.074),(245,352,-.114,.068),(222,389,-.127,.049),(206,395,-.137,.026),(190,379,-.141,0)])
]
def make_rows(name,A,B,N,h,d,category,src):
 C=(A+B)/2;length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))];t=length/length[-1]
 # Actual source/inferred depth controls; station IDs preserve common crown
 # index roster even when each whole lock arc-length parameter differs.
 locks.append(dict(name=name,category=category,stations=t.tolist(),railLeft=A.tolist(),railRight=B.tolist(),normalHints=N.tolist(),frontHeight=h.tolist(),backDepth=d.tolist(),crownRequired=list(range(len(crownY)))if category.startswith('crown')else [],sourceControls=src,scope='Actual source visible screen guides; hidden depth inferred, physical adapted head support measured where available.'))
def free_rails(p,w,N,firstDir=None):
 A=[];B=[];why=[]
 for i in range(len(p)):
  tang=unit(p[min(len(p)-1,i+1)]-p[max(0,i-1)])
  rad=unit(N[i]);axis=unit(np.cross(rad,tang))
  if i==0 and firstDir is not None and np.dot(axis,firstDir)<0:axis=-axis 
  elif i and np.dot(axis,why[-1])<0:axis=-axis
  why.append(axis);A.append(p[i]-.5*w[i]*axis);B.append(p[i]+.5*w[i]*axis)
 return np.array(A),np.array(B)
for k,(name,controls0) in enumerate(fringe+rear):
 lo,hi=E[k],E[k+1];A,B,N,h,d=crown_prefix(lo,hi)
 ttheta=(lo+hi)*np.pi/360;mid=(A[-1]+B[-1])/2;wid=np.linalg.norm(A[-1]-B[-1])
 controls=[[*mid,wid]]
 for x,y,z,w in controls0:
  pt=fw(x,y,z)
  if k<len(fringe):
   s=front_surface(pt[0],pt[1]); 
   if s is not None and s>-0.05:pt[2]=max(pt[2],s+.005)
  controls.append([*pt,w])
 p,w,q=interpolate_ctrl(controls)
 normals=np.tile([np.sin(ttheta),.07,np.cos(ttheta)],(len(p),1))
 if k<len(fringe):
  # free forelock faces slightly more frontal after release.
  blend=np.clip(q/.8,0,1)
  target=np.array([math.sin(ttheta)*.45,.025,.90])
  normals=(1-blend[:,None])*normals+blend[:,None]*target
 else:
  # broad rear drape rotates toward rear through the distal strand.
  blend=np.clip(q/.7,0,1);target=np.array([math.sin(ttheta)*.35,.04,-.95])
  normals=(1-blend[:,None])*normals+blend[:,None]*target
 normals=np.array([unit(n)for n in normals]);AA,BB=free_rails(p,w,normals,B[-1]-A[-1]);AA[0]=A[-1];BB[0]=B[-1]
 hh=np.minimum(w*.105,.0045);dd=np.minimum(w*.060,.0032);hh[0]=h[-1];dd[0]=d[-1]
 AA[-1]=p[-1];BB[-1]=p[-1];hh[-1]=dd[-1]=0
 make_rows(name,np.r_[A,AA[1:]],np.r_[B,BB[1:]],np.r_[N,normals[1:]],np.r_[h,hh[1:]],np.r_[d,dd[1:]],'crown-front-dark'if k<7 else'crown-rear-dark',controls0)
# Individual long temple and pink inner ribbons. Source observed front hanging
# rails terminate at collar; rear inner pink curves extend below dark tips.
side=[
 ('temple.left-long',[(278,198,.066,.058),(283,247,.073,.054),(283,295,.079,.049),(286,334,.091,.043),(304,359,.105,.029),(324,372,.112,.014),(332,360,.114,0)],-.55),
 ('temple.left-inner-dark',[(298,216,.070,.034),(298,263,.076,.031),(304,307,.085,.029),(312,340,.098,.024),(327,352,.111,.011),(339,347,.113,0)],-.42),
 ('temple.right-long',[(444,197,.066,.057),(443,248,.071,.053),(439,296,.080,.050),(432,337,.091,.046),(415,361,.105,.031),(402,375,.110,.015),(394,366,.114,0)],.55),
 ('temple.right-inner-dark',[(424,216,.071,.035),(425,263,.078,.031),(419,305,.089,.029),(412,340,.100,.024),(398,352,.112,.012),(391,347,.116,0)],.42),
 ('pink.left-side',[(285,222,-.026,.048),(288,268,-.026,.058),(285,309,-.045,.059),(274,353,-.071,.052),(260,411,-.098,.040),(257,470,-.116,.025),(261,486,-.123,0)],-.70),
 ('pink.right-side',[(444,221,-.026,.048),(437,268,-.026,.058),(442,310,-.046,.059),(448,353,-.074,.052),(460,411,-.100,.040),(465,463,-.117,.024),(462,483,-.125,0)],.70),
]
pink=[
 ('pink.rear-right-exterior',[(443,220,-.059,.053),(458,281,-.086,.062),(460,355,-.113,.063),(469,414,-.137,.049),(495,470,-.151,.032),(502,479,-.153,0)]),
 ('pink.rear-right-center',[(415,238,-.100,.058),(423,305,-.116,.064),(430,382,-.135,.065),(438,454,-.150,.050),(425,488,-.157,.025),(413,509,-.160,0)]),
 ('pink.rear-inner-right',[(389,236,-.113,.060),(394,305,-.124,.064),(399,390,-.140,.066),(397,458,-.150,.051),(409,500,-.160,.025),(420,513,-.162,0)]),
 ('pink.rear-inner-left',[(334,236,-.113,.061),(325,305,-.124,.065),(322,390,-.140,.065),(330,458,-.151,.049),(361,500,-.163,.024),(389,516,-.165,0)]),
 ('pink.rear-left-center',[(304,238,-.100,.056),(298,305,-.117,.064),(294,382,-.136,.064),(287,453,-.150,.050),(300,488,-.157,.028),(319,509,-.160,0)]),
 ('pink.rear-left-exterior',[(277,220,-.059,.053),(263,282,-.086,.063),(259,355,-.114,.060),(250,415,-.137,.049),(231,470,-.151,.032),(224,479,-.153,0)])
]
def independent(name,ctrl,sign,pink=False,back=False):
 cs=[]
 for x,y,z,w in ctrl:
  pt=fw(x,y,z)
  if not pink:
   s=front_surface(pt[0],pt[1])
   if s is not None and s>-.05:pt[2]=max(pt[2],s+.0045)
  cs.append([*pt,w])
 p,w,q=interpolate_ctrl(cs)
 n0=np.array([sign,.03,-.8 if back else .65])
 if pink and not back:n0=np.array([sign,.02,.40])
 N=np.tile(unit(n0),(len(p),1));AA,BB=free_rails(p,w,N)
 # Root starts as finite sheet (intentional shallow buried attachment) and
 # free tip a single actual vertex.
 hh=np.minimum(w*.105,.0044);dd=np.minimum(w*.055,.0029);hh[-1]=dd[-1]=0;AA[-1]=p[-1];BB[-1]=p[-1]
 make_rows(name,AA,BB,N,hh,dd,'under-pink'if pink else'free-front-dark',ctrl)
for name,ctrl,sign in side:independent(name,ctrl,sign,name.startswith('pink'))
for name,ctrl in pink:independent(name,ctrl,.25 if 'right'in name else -.25,True,True)
# Ahoge genuine returning arch in actual front/back source, distinct thin
# tapered crest, no torus primitive. Profile depth inferred, near crown root.
ctrl=[(384,97,-.012,.019),(367,77,-.007,.015),(350,65,-.006,.015),(344,73,-.005,.014),(345,92,-.005,.010),(352,104,-.006,0)]
cs=[[*fw(x,y,z),w]for x,y,z,w in ctrl];p,w,q=interpolate_ctrl(cs,6);N=np.tile([0,0,1],(len(p),1));AA,BB=free_rails(p,w,N);hh=np.minimum(w*.15,.002);dd=hh*.8;AA[-1]=BB[-1]=p[-1];hh[-1]=dd[-1]=0;make_rows('ahoge.returning-arch',AA,BB,N,hh,dd,'ahoge-dark',ctrl)
# Same source chart root station positions on both seam sides, exact equality.
# Compare actual raw rails prefix (the last seam wraps from 270 to -90).
pairs=[]
for i in range(15):
 a=locks[i];b=locks[(i+1)%15];x=np.array(a['railRight'][:len(crownY)]);y=np.array(b['railLeft'][:len(crownY)]);pairs.append(float(np.max(abs(x-y))))
assert max(pairs)<1e-12,pairs
out={'sourceFilm':'gemini-full-body-with-hair.mp4','sourceMaskExtents':ens,'sourceGauge':{'pixelsPerMeter':px,'frontAxisPx':x0,'topRawY':65,'topY':cy},'crownY':crownY.tolist(),'commonCrownRailMaxDifferenceM':max(pairs),'locks':locks,'elapsedSeconds':time.monotonic()-T0}
(D/'hair-guides-v1.json').write_text(json.dumps(out,indent=2)+'\n');print('actual guide count',len(locks),'shared rails',max(pairs),'seconds',out['elapsedSeconds'])
