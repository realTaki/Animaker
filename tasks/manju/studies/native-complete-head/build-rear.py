"""Complement the exact ORIGINAL native Manju anterior shell, not a remesh.
One original 3D rear surface from real source-visible side/occipital stations.
Each rear transverse continuation starts on the existing true front rim and
inherits its physical first lateral tangent; upper/lower posterior route is
one continuous spatial curve, no global horizontal forehead/jaw ring warp.
Rear geometry only. Neck/ears after the actual global seam gate.
"""
from pathlib import Path
import json,hashlib,collections,sys,os
import numpy as np
from scipy.interpolate import PchipInterpolator,CubicSpline
D=Path(__file__).resolve().parent;O=Path(os.environ.get('ANIMA_COMPLETE_DIR',str(D)));O.mkdir(parents=True,exist_ok=True);repair=bool(os.environ.get('ANIMA_CRANIAL_REPAIR'));rearCurvature=bool(os.environ.get('ANIMA_REAR_CURVATURE'));assert not(repair and rearCurvature);N=D.parent;ST=N.parent;sys.path.insert(0,str(ST.parents[1]/'base/qa'))
from strict_crossing_gate import exact,cross_exact
base=np.load(N/'front.npz');front=np.load(N/'aperture.npz');X=base['P'];P=front['P'];S,C,E0,E1=[front[k]for k in ('S','C','E0','E1')];F0=np.vstack([S,C,E0,E1])
cfg=json.loads((N/'front-receipt.json').read_text())['parameters'];Y=np.asarray(cfg['y']);U=np.asarray(cfg['u']);M=len(U);assert M==25 and len(X)==677
originalP=P.copy()
def ramp(t):
 q=np.clip(t,0,1);return q*q*q*(10+q*(-15+6*q))
w=np.asarray(cfg['width']);c=np.asarray(cfg['broadFrontDepth']);s=np.asarray(cfg['sideDepth'])
W=CubicSpline(w[:,0],w[:,1]**2,bc_type='natural');Z=CubicSpline(c[:,0],c[:,1],bc_type='natural');Side=CubicSpline(s[:,0],s[:,1],bc_type='natural')
def upper_fill(q):
 out=q.copy();x,y=q[:,:2].T;den=np.sqrt(np.maximum(W(np.clip(y,.008,.998)),1e-14));u=np.clip(abs(x)/den,0,1)
 # Genuine source axial widths and profile already match, oblique lacks
 # quadrant volume. Preserve X/Y and every actual face point <=.43H;
 # smooth upper cranial lateral depth term vanishes at center and seam.
 amp=.75*np.maximum(Z(np.clip(y,.008,.998))-Side(np.clip(y,.008,.998)),0)*ramp((y-.43)/.14)
 dz=amp*u*u*(1-u*u);dz[(y<=.43)|(abs(x)<1e-9)|(abs(u-1)<1e-6)]=0
 out[:,2]+=dz;return out.astype('float32').astype(float)
if repair:
 P=upper_fill(P);X=upper_fill(X)
 assert np.array_equal(P[:,:2],originalP[:,:2]) and np.array_equal(P[originalP[:,1]<=.43],originalP[originalP[:,1]<=.43])

# Signed approximate real source posterior profile from two prior +/-side
# views. Top-to-lower occiput uses observed broad guide; below y~.11 rear
# underside is inferred through independently authored chin-to-throat route.
# Nominal station -> actual rear center height, depth. Neither a global
# front ring nor an abrupt lower station transition.
rails=np.array([
 [.008,.008,.308],[.025,.010,.110],[.05,.027,-.015],[.075,.055,-.113],
 [.105,.100,-.149],[.135,.135,-.162],[.154,.154,-.173],[.175,.175,-.198],
 [.198,.198,-.227],[.225,.225,-.254],[.239,.239,-.266],[.255,.255,-.280],
 [.276,.276,-.307],[.30,.30,-.325],[.35,.35,-.361],[.40,.40,-.392],
 [.45,.45,-.410],[.50,.50,-.419],[.55,.55,-.423],[.60,.60,-.424],
 [.65,.65,-.415],[.70,.70,-.405],[.76,.76,-.381],[.84,.84,-.336],
 [.905,.905,-.275],[.95,.95,-.211],[.98,.98,-.144],[.998,.998,-.012]])
back=PchipInterpolator(rails[:,0],rails[:,1:],axis=0)
# Original rear patch station arc, with near-interface sampling for true
# tangent continuity; additional lateral support for later actual ear cuts.
T=np.array([0,.018,.043,.075,.12,.18,.25,.34,.44,.56,.69,.82,.93,1.])
def curve(p,d,y,prev,prev2):
 q=back(y);p3=np.array([0.,q[0],q[1]])
 assert p[0]>0 and p[2]>p3[2]
 # Actual geometric seam tangent is the measured outermost edge in original
 # front row. Short arc-length constraints preserve source skull width,
 # never make a lateral bulging independent shell.
 d=d/np.linalg.norm(d);scale=min(.060,.019/max(d[0],1e-5),.24*(p[2]-p3[2])/max(-d[2],1e-5))
 p1=p+scale*d;p2=np.array([p[0]*.55,p3[1],p3[2]])
 if rearCurvature:
  # Rear-only rounded continuation. Parameter s is measured remaining
  # source posterior depth fraction, with smooth angular sampling. Match the
  # actual two original adjacent front meridian secants: dx/ds and its local
  # curvature, not copied stored normals. Compact quintic correction merges
  # into an oval with zero position, first and second derivative at s=.25.
  dep=p[2]-p3[2];s1=(p[2]-prev[2])/dep;s2=(p[2]-prev2[2])/dep
  assert s2<s1<0
  a0=(p[0]-prev[0])/-s1;a1=(prev[0]-prev2[0])/(s1-s2);b0=2*(a0-a1)/(-s2)
  angle=np.pi/2*T;u=np.sin(angle);xx=p[0]*np.cos(angle);w=.25
  t=np.clip(u/w,0,1);h10=t-6*t**3+8*t**4-3*t**5;h20=.5*t*t*(1-t)**3
  xx+=a0*w*h10+(b0+p[0])*w*w*h20
  yy=p[1]+(p3[1]-p[1])*ramp(u);zz=p[2]-dep*u
  B=np.c_[xx,yy,zz];B[0]=p;B[-1]=p3
  assert (B[:-1,0]>0).all()
  return B

 t=T[:,None];B=(1-t)**3*p+3*t*(1-t)**2*p1+3*t*t*(1-t)*p2+t**3*p3
 if repair:
  dep=p[2]-p3[2]
  c2=np.array([p[0]*1.00,p[1],p[2]-.28*dep]);c3=np.array([p[0]*.89,p3[1],p[2]-.67*dep]);c4=np.array([p[0]*.52,p3[1],p3[2]])
  B5=(1-t)**5*p+5*t*(1-t)**4*p1+10*t*t*(1-t)**3*c2+10*t**3*(1-t)**2*c3+5*t**4*(1-t)*c4+t**5*p3
  w=ramp((y-.43)/.14);B=(1-w)*B+w*B5
 return B
Q=P.tolist();P0=len(Q);rows=[];rearFaces=[];rearPolys=[]
for r,y in enumerate(Y[1:-1]):
 l=1+r*M;ri=l+M-1;assert np.array_equal(P[ri],X[ri])and np.array_equal(P[l],X[l])
 B=curve(P[ri],P[ri]-P[ri-1],y,P[ri-1],P[ri-2])
 # Use original exact source seam endpoints and one true posterior midline.
 a=[ri]
 for v in B[1:]:
  a.append(len(Q));Q.append(v.tolist())
 for v in B[-2:0:-1]:
  a.append(len(Q));q=v.copy();q[0]*=-1;Q.append(q.tolist())
 a.append(l);rows.append(a)
assert len(set(map(len,rows)))==1
# Match shared directed front boundary; actual outward rear topology.
def add(p):
 rearPolys.append(p);rearFaces.extend([p]if len(p)==3 else [[p[0],p[1],p[2]],[p[0],p[2],p[3]]])
chin=0;top=len(X)-1
for j in range(len(rows[0])-1):add([chin,rows[0][j+1],rows[0][j]])
for a,b in zip(rows,rows[1:]):
 for j in range(len(a)-1):add([a[j],a[j+1],b[j+1],b[j]])
for j in range(len(rows[-1])-1):add([rows[-1][j],rows[-1][j+1],top])
Q=np.asarray(Q,'float32').astype(float);R=np.asarray(rearFaces,int);F=np.vstack([F0,R])
def edges(f):
 e=collections.defaultdict(list)
 for k,t in enumerate(f):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append((k,int(a),int(b)))
 return e
e=edges(F);bad=[u for u,l in e.items()if len(l)>2 or len(l)==2 and l[0][1:]!=l[1][1:][::-1]]
a=Q[F];n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);area=np.linalg.norm(n,axis=1);assert(area>1e-12).all();n/=area[:,None];bd=sum(len(l)==1 for l in e.values())
# A single closed head before the actual neck aperture cut.
assert not bad and bd==0,(len(bad),bad[:6],bd)
pair=exact(Q,F,np.ones(len(F),bool));cross=len(cross_exact(Q,F0,Q,R))
seam=[]
for u,l in e.items():
 if len(l)==2 and (l[0][0]<len(F0))!=(l[1][0]<len(F0)):
  seam.append(float(np.degrees(np.arccos(np.clip(n[l[0][0]]@n[l[1][0]],-1,1)))))
rec={'scope':('Exact complete original face with rear-only measured two-secant tangent/curvature and compact C2 correction into oval posterior arc; no face coordinate changes.' if rearCurvature else 'Upper cranium Z-only source-envelope correction, all original facial points <=.43H and every index unchanged; tangent-aware original rear patch. Closed before neck/ear cuts. No raw HJT geometry.' if repair else 'Exact original e94ab2aa native Manju front geometry plus independently authored tangent-aware rear spatial patch. Closed before source-informed neck aperture. No raw HJT geometry.'),'originalNativeGlbSHA256':hashlib.sha256((N/'native-face.glb').read_bytes()).hexdigest(),'originalFrontIndexTriangles':len(F0),'originalFrontUnchangedPositionTriangles':int(np.sum(np.all(P[F0]==originalP[F0],axis=(1,2)))),'originalFrontPositionArrayExact':bool(np.array_equal(Q[:len(P)],originalP)),'frontUpperCranialOnlyChangedPositions':int(np.count_nonzero(np.any(P!=originalP,axis=1))),'frontFaceBelow43Exact':bool(np.array_equal(P[originalP[:,1]<=.43],originalP[originalP[:,1]<=.43])),'maxUpperCranialZShiftH':float(np.max(abs(P[:,2]-originalP[:,2]))),'cranialRepair':repair,'rearMeasuredCurvatureContinuation':rearCurvature,'newRearTriangles':len(R),'weldedUsedVertices':len(np.unique(F)),'totalTriangles':len(F),'closedBoundaryEdges':bd,'wrongWindingNonmanifold':len(bad),'degenerate':int((area<=1e-12).sum()),'strictGlobal':len(pair),'strictFrontRear':cross,'strictPairExamples':pair[:20].tolist(),'physicalFrontRearSeam':{'edges':len(seam),'p95Deg':float(np.percentile(seam,95)),'maxDeg':max(seam)},'actualBoundsH':[Q[F].min((0,1)).tolist(),Q[F].max((0,1)).tolist()],'rearProfileSemanticRails':rails.tolist(),'rearCurveSampling':T.tolist()}
print(json.dumps(rec,indent=2));assert not len(pair)and not cross
(O/'rear-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');np.savez_compressed(O/'rear.npz',P=Q,S=S,C=C,E0=E0,E1=E1,R=R,originalFrontCount=len(P))
(O/'rear-cage.json').write_text(json.dumps({'vertices':Q.tolist(),'faces':rearPolys,'sharedActualFrontBoundary':True},separators=(',',':')))
