"""Independent original anime front shell study for Manju. No HJT coordinates,
index patterns or model geometry. Actual Manju registered front/side visible
source measurements constrain a single broad anterior surface. Two independent
sparse vertical rails (base centre and side recession) plus narrow local nose
and mouth controls, one C2 global chart. Rear/ears/neck intentionally excluded.
"""
from pathlib import Path
import json,sys,collections,hashlib
import numpy as np
from scipy.interpolate import CubicSpline
D=Path(__file__).resolve().parent;PARENT=D.parent
sys.path.insert(0,str(PARENT.parents[1]/'base/qa'))
from strict_crossing_gate import exact
# y is normalized source camera H, actual front observed span above ears;
# lower face approximate manually observed skin-edge rather than ear mask.
# Source f0 crown y41, centre x152, H264. See frozen observation receipt.
w=np.array([[.008,0],[.025,.096],[.05,.15],[.075,.189],[.10,.216],[.125,.246],[.15,.269],[.175,.289],[.2,.298],[.225,.310],[.25,.320],[.3,.338],[.35,.362],[.4,.391],[.45,.398],[.5,.411],[.55,.415],[.6,.413],[.65,.409],[.7,.398],[.75,.383],[.8,.356],[.85,.324],[.9,.275],[.95,.203],[.98,.134],[.998,0]])
# Coarse original source side support (not true depth at a fixed semantic
# point). Remove sharp nose/lip silhouette from broad centre; add each only
# as a narrow local anatomical term. Broad side support is a smooth separate
# shape design informed by source same-view outline and coarse guide, not
# transferred HJT numbers or prior flawed face mesh.
center=np.array([[.008,.308],[.025,.319],[.05,.329],[.075,.340],[.10,.352],[.125,.360],[.15,.366],[.175,.371],[.2,.373],[.225,.374],[.25,.373],[.30,.373],[.35,.378],[.4,.389],[.45,.405],[.5,.417],[.55,.422],[.6,.420],[.65,.414],[.7,.400],[.75,.384],[.8,.361],[.85,.324],[.9,.273],[.95,.201],[.98,.131],[.998,-.012]])
side=np.array([[.008,.308],[.025,.247],[.05,.202],[.075,.188],[.10,.187],[.125,.184],[.15,.174],[.175,.156],[.20,.140],[.25,.110],[.30,.090],[.35,.078],[.40,.065],[.45,.038],[.50,.008],[.55,-.001],[.60,-.005],[.65,-.008],[.70,-.011],[.8,-.013],[.9,-.013],[.998,-.012]])
# Actual single authored native control family. C2 across the entire face;
# no separate neck/throat PCHIP or transverse join. Squared width avoids an
# arbitrary hard horizontal shelf at the upper/lower perimeter.
W=CubicSpline(w[:,0],w[:,1]**2,bc_type='natural');Z=CubicSpline(center[:,0],center[:,1],bc_type='natural');S=CubicSpline(side[:,0],side[:,1],bc_type='natural')
query=np.linspace(w[0,0]+1e-6,w[-1,0]-1e-6,1000);assert W(query).min()>0
# Locally independent physical feature controls. Numeric source approx side:
# nose front .429-.434H at y .225-.25 H; mouth profile .39H y.15.
feature={'nose':{'amp':.055,'y':.239,'wy':.047,'wx':.045},'lip':{'amp':.026,'y':.154,'wy':.027,'wx':.069}}
# Interior can be adjusted by semantic controls without modifying wide outer
# collar. Each control uses fixed surface coordinates, not camera angles.
def shape(u,y):
 x=np.sqrt(max(0.,float(W(y))))*u
 mid=float(S(y));front=float(Z(y))
 base=mid+(front-mid)*(1-u*u)
 # Wrap nose and lip into a narrow area with zero at face side and smooth
 # support. Large crease should not extend into cheek (outside x=.1H).
 for p in feature.values():
  base+=p['amp']*np.exp(-((x/p['wx'])**2)-((y-p['y'])/p['wy'])**2)*(1-u*u)**2
 return [float(x),float(y),float(base)]
# Front-only patch, no facial topology copied from any other character.
# Denser around observable eye aperture/nose only. Fixed semantic columns;
# future subpatch boundary chosen by these existing IDs.
U=np.array([-1,-.95,-.88,-.79,-.69,-.59,-.48,-.37,-.27,-.19,-.11,-.05,0,.05,.11,.19,.27,.37,.48,.59,.69,.79,.88,.95,1.])
Y=np.array([.008,.025,.05,.075,.105,.135,.154,.175,.198,.225,.239,.255,.276,.30,.325,.350,.375,.40,.43,.48,.54,.60,.68,.76,.84,.905,.95,.98,.998])
M=len(U);Q=[];faces=[];labels=[];patch=[];poly=[]
# Preserve single crown and chin vertex; regular grid throughout actual skin.
Q.append(shape(0,Y[0]));labels.append('chin.tip')
for i,y in enumerate(Y[1:-1],1):
 for j,u in enumerate(U):Q.append(shape(u,y));labels.append(f'face.row{i:02d}.meridian{j:02d}')
top=len(Q);Q.append(shape(0,Y[-1]));labels.append('crown.tip')
def add(f,region):
 T=np.array([Q[j]for j in f]);p=T[:,:2];A=sum(a[0]*b[1]-a[1]*b[0]for a,b in zip(p,np.roll(p,-1,axis=0)))
 assert abs(A)>1e-12
 if A<0:f=f[::-1]
 poly.append(f)
 tri=[f]if len(f)==3 else [[f[0],f[1],f[2]],[f[0],f[2],f[3]]]
 faces.extend(tri);patch.extend([region]*len(tri))
for j in range(M-1):add([0,1+j,1+j+1],'outer')
for i,y in enumerate(Y[1:-2],1):
 a=1+(i-1)*M;b=a+M
 for j in range(M-1):
  q=[a+j,a+j+1,b+j+1,b+j]
  # Inner eye module is an original semantic region only; common collar
  # remains authored by one whole parent field. It is not extra overlapping
  # geometry in the assembled physical result.
  mod=(.225<=Y[i] and Y[i+1]<=.48 and abs(U[j])<=.95 and abs(U[j+1])<=.95)
  core=(.255<=Y[i] and Y[i+1]<=.43 and abs(U[j])<=.88 and abs(U[j+1])<=.88)
  add(q,'eye.core'if core else 'eye.collar'if mod else 'outer')
a=1+(len(Y)-3)*M
for j in range(M-1):add([a+j,a+j+1,top],'outer')
P=np.asarray(Q,'float32').astype(float);F=np.asarray(faces,int);patch=np.asarray(patch)
assert len(P)==len(set(map(tuple,P)))
def edges(F):
 e=collections.defaultdict(list)
 for k,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):e[tuple(sorted((a,b)))].append((k,a,b))
 return e
E=edges(F);bad=[e for e,l in E.items()if len(l)>2 or len(l)==2 and l[0][1:]!=l[1][1:][::-1]]
N=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);A=np.linalg.norm(N,axis=1);assert np.all(A>1e-12) and np.all(N[:,2]>0)
N/=A[:,None];strict=exact(P,F,np.ones(len(F),bool));assert not bad and not len(strict)
# Report actual geometric folds separately from intended nasal region.
angles=[]
for e,lf in E.items():
 if len(lf)!=2:continue
 a,b=[t[0]for t in lf];x,y,z=P[list(e)].mean(0)
 if .08<abs(x)<.28 and .08<y<.45:angles.append(float(np.degrees(np.arccos(np.clip(N[a]@N[b],-1,1)))))
R={'scope':'Original Manju visible front carrier only; no posterior skull, ears, neck, or rig. Same C2 chart and independent narrow nose/lip; no HJT shape/geometry copied. Approx actual camera source, no external 3D truth.','actualSourceCamerasSha256':hashlib.sha256((PARENT/'registered-cameras.json').read_bytes()).hexdigest(),'sourceCoarseGuideSha256':hashlib.sha256((PARENT/'coarse-guide.json').read_bytes()).hexdigest(),'V':len(P),'polygonFaces':len(poly),'triangles':len(F),'edges':len(E),'boundaryEdges':sum(len(x)==1 for x in E.values()),'Euler':len(P)-len(E)+len(F),'wrongWindingOrNonmanifold':len(bad),'strictSelf':len(strict),'degenerate':int((A<=1e-12).sum()),'frontProjectedFlips':int((N[:,2]<=0).sum()),'semanticTriangleCounts':dict(collections.Counter(patch.tolist())),'sideCheekNormalTurn':{'edges':len(angles),'p95Deg':float(np.percentile(angles,95)),'maxDeg':max(angles),'over40':sum(a>40 for a in angles)},'parameters':{'width':w.tolist(),'broadFrontDepth':center.tolist(),'sideDepth':side.tolist(),'localFeature':feature,'u':U.tolist(),'y':Y.tolist()}}
(D/'front-receipt.json').write_text(json.dumps(R,indent=2)+'\n');(D/'front-cage.json').write_text(json.dumps({'vertices':P.tolist(),'faces':poly,'vertexSemanticIDs':labels},separators=(',',':')));np.savez_compressed(D/'front.npz',P=P,F=F,region=patch)
print(json.dumps({k:v for k,v in R.items()if k!='parameters'},indent=2))
