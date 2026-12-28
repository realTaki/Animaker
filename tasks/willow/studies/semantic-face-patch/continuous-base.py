"""Original whole continuous Willow face carrier before eye-region extraction.
Manually authored semantic *spatial meridians* in a single continuous 3D
interpolated guide network. Not a front depth graph, not the previous ring
solver/ellipsoid, not separate eye panels, and no imported third-party shape.
Rows are semantic chart parameter stations (their physical Y varies between
meridians). Crown pole and underjaw-to-neck are genuinely spatial. Source
camera estimates are separately recorded actual visible aperture observations.
Eyes/mouth are not cut yet; this is the common smooth skin base, no ears yet.
"""
from pathlib import Path
import os
import json,math,sys,numpy as np
from scipy.interpolate import PchipInterpolator,CubicHermiteSpline,CubicSpline
from collections import defaultdict
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ['ANIMAKE_WILLOW_STUDY_DIR']) if 'ANIMAKE_WILLOW_STUDY_DIR' in os.environ else BASE/'dist/face-semantic-study';S=.414/350
sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
obs=json.loads((D/'continuous-base-source-observations.json').read_text())
fair='--fair' in sys.argv
macro='--macro' in sys.argv or fair
stem='continuous-base-local-c1' if fair else ('continuous-base-macro' if macro else 'continuous-base')
# Guide coordinates are [positive-X offset from center, source-v, forward
# depth pixel equivalent]. Each column is a manually authored spatial
# meridian, not a circular section. Side chart profile and source front
# silhouette are separately observed; intermediate cheek/temple guides are
# shape hypotheses consistent with approximate source apertures and silhouettes.
# Columns center-front, inner orbital, mid cheek, lateral orbital, temple
# lateral, occiput diagonal, back center: theta 0/18/38/62/90/130/180.
theta=np.deg2rad([0,18,38,62,90,130,180])
key=[
 ('crown',[(0,40,0)]*7),
 ('upper crown arc',[(0,47,33),(11,46,32),(23,46,25),(31,45,13),(34,45,0),(26,46,-23),(0,47,-34)]),
 ('crown forehead',[(0,65,70),(18,64,66),(40,63,54),(56,62,30),(65,62,-1),(47,64,-49),(0,65,-68)]),
 ('upper forehead',[(0,92,93),(26,92,89),(54,91,78),(76,91,45),(83,91,-4),(60,92,-65),(0,92,-91)]),
 ('forehead',[(0,126,101),(30,126,95),(62,125,82),(86,125,49),(96,126,-1),(68,126,-76),(0,126,-103)]),
 ('brow plane',[(0,151,100),(29,151,91),(58,150,83),(84,151,57),(97,151,1),(68,151,-78),(0,151,-105)]),
 ('orbit surface',[(0,180,96),(28,180,85),(53,180,83),(77,181,64),(89,180,12),(64,179,-68),(0,177,-101)]),
 ('upper cheek',[(0,203,100),(25,203,91),(49,202,87),(71,204,61),(82,203,18),(58,203,-59),(0,201,-91)]),
 ('lower cheek / nose base',[(0,228,104),(22,227,95),(43,227,86),(63,227,58),(76,227,23),(54,228,-45),(0,225,-72)]),
 ('mouth support',[(0,246,101),(13,246,90),(32,245,84),(54,244,57),(64,244,28),(46,245,-28),(0,243,-54)]),
 ('mandible',[(0,269,91),(14,267,88),(26,264,77),(38,263,55),(46,263,36),(32,264,-20),(0,261,-45)]),
 ('chin / jaw underside',[(0,289,81),(9,286,76),(16,282,66),(22,278,54),(26,277,44),(22,275,-9),(0,272,-45)]),
 ('upper neck',[(0,285,36),(10,285,30),(21,282,21),(29,279,5),(34,279,-9),(24,279,-35),(0,279,-48)]),
 ('neck',[(0,311,21),(10,311,18),(21,310,10),(29,309,-4),(33,309,-13),(24,310,-43),(0,311,-53)]),
 ('neck base',[(0,340,20),(13,340,15),(27,340,7),(37,340,-7),(43,340,-18),(32,340,-48),(0,340,-64)])
]
if macro:
 # One source-supported macro adjustment, not a local view-conditional warp:
 # measured front mask at y242..277 shows lower face halfwidth missing
 # 8.5–12.5 px. Keep the superior skull rails exactly. Adjust cheek/jaw
 # widths, remove the side-circle pinch, and insert one spatial submandibular
 # support station so the neck doesn't meet a smaller inverted chin ring.
 repl={
 'brow plane':[(0,151,100),(29,151,94),(58,150,83),(84,151,57),(97,151,1),(68,151,-78),(0,151,-105)],
 'orbit surface':[(0,180,96),(28,180,90),(53,180,80),(77,181,64),(89,180,12),(64,179,-68),(0,177,-101)],
 'upper cheek':[(0,203,100),(25,203,95),(50,202,86),(73,204,66),(86,203,18),(61,203,-59),(0,201,-91)],
 'lower cheek / nose base':[(0,228,103),(23,227,99),(46,227,88),(68,227,68),(82,227,23),(59,228,-45),(0,225,-72)],
 'mouth support':[(0,246,101),(15,246,97),(38,245,87),(62,244,63),(76,244,28),(53,245,-28),(0,243,-54)],
 'mandible':[(0,268,91),(18,267,88),(32,264,79),(48,263,58),(56,263,36),(40,264,-20),(0,261,-45)],
 'chin / jaw underside':[(0,288,81),(12,286,76),(23,282,62),(32,276,37),(37,273,6),(28,273,-30),(0,272,-45)],
 }
 key=[(name,repl.get(name,data))for name,data in key]
 j=next(i for i,(n,_)in enumerate(key)if n=='upper neck')
 key.insert(j,('submandibular bridge',[(0,286,55),(10,285,50),(20,282,35),(30,279,18),(35,276,-4),(25,276,-34),(0,276,-47)]))
# Keep guide stations and sample budget unchanged; one localized fairing
# candidate. Main observed silhouette coordinates are retained. Round only
# the narrow center chin support by <1 pixel-equivalent.
if fair:
 key=[(n,[(0,288.5,81),(12,286.8,76),(23,282.8,62),*a[3:]] if n=='chin / jaw underside' else a) for n,a in key]
K=np.array([a for n,a in key],float)
# No generic spherical shape. Vertical parameter from actual largest guide
# chord in each successive semantic zone. Shape-preserving cubic Hermite
# interpolation per spatial coordinate along guide paths, preventing uniform
# Catmull-Rom overshoot. Angular interpolation across mirrored spatial guide
# paths shares smooth derivative at center front and posterior.
ss=np.r_[0,np.cumsum(np.max(np.linalg.norm(np.diff(K,axis=0),axis=2),axis=1))]
ss/=ss[-1]
# Retain macro parameter stations bit-for-bit when the local chin control
# shifts a fraction of a pixel. Avoid unintentionally redistributing the
# entire carrier's actual sampling/mesh outside the local regions.
if fair:
 km=K.copy();ii=next(i for i,(n,_) in enumerate(key) if n=='chin / jaw underside');km[ii,:3]=[(0,288,81),(12,286,76),(23,282,62)]
 ss=np.r_[0,np.cumsum(np.max(np.linalg.norm(np.diff(km,axis=0),axis=2),axis=1))];ss/=ss[-1]
Vinterp=PchipInterpolator(ss,K,axis=0)
if fair:
 named={n:i for i,(n,_) in enumerate(key)}
 # A continuous C2 interpolation THROUGH the same spatial control stations;
 # end first derivatives pinned to the existing guide curves. Only front
 # region changed, not entire posterior or source outer head geometry.
 ranges=[(named['brow plane'],named['lower cheek / nose base']),(named['mandible'],named['neck'])]
 localsplines=[]
 for a,b in ranges:
  yy=ss[a:b+1]
  sp=CubicSpline(yy,K[a:b+1],axis=0,bc_type=((1,Vinterp(ss[a],1)),(1,Vinterp(ss[b],1))))
  localsplines.append((ss[a],ss[b],sp))
def angular_interp(Q):
 # Q is spatial guide positions at the selected vertical parameter.
 M=Q.copy();M[:,0]*=-1
 xs=np.r_[-theta[:0:-1],theta,2*np.pi-theta[-2::-1]]
 vals=np.vstack([M[:0:-1],Q,M[-2::-1]])
 # Extended mirrored PCHIP across both center boundaries, same true tangent.
 return PchipInterpolator(xs,vals,axis=0)
def eval_surface(v,t):
 q=Vinterp(v);vtx=angular_interp(q)(t)
 if fair:
  for lo,hi,sp in localsplines:
   if lo<v<hi:
    qq=sp(v);pv=angular_interp(qq)(t)
    # Broad smooth angular weight, posterior untouched exactly. This targets
    # forehead/bridge and actual underjaw curvature, not global shape.
    w=np.clip((np.deg2rad(95)-np.abs(t))/np.deg2rad(35),0,1);w=w*w*w*(10-15*w+6*w*w)
    vtx=vtx*(1-w[:,None])+pv*w[:,None]
    break
 # Local small actual-source nose profile: a compact C2 forward displacement
 # on a smooth common spatial carrier, NOT a separate eye/cheek lens. Source
 # profile's tip near v214 projects ~114 vs base 102 after camera uncertainty.
 X=vtx[:,0];Y=vtx[:,1];
 def cp(z):return np.maximum(0,1-z*z)**3
 if fair:
  # A soft localized compact Gaussian-like relief with actual profile
  # amplitude, broader tangent support instead of a double-narrow bump.
  # C2 cutoff is outside two sigma. Never move posterior or ear.
  rx=X/8.5;ry=(Y-214.)/7.5;rr=np.sqrt(rx*rx+ry*ry)
  cut=np.clip(3-rr,0,1);cut=cut**3*(10-15*cut+6*cut*cut)
  nose=10.8*np.exp(-.5*rr*rr)*cut
 else:nose=(10.8*cp(X/16.5)*cp((Y-214.)/13.5) if macro else 11.3*cp(X/13.5)*cp((Y-214.)/12.5))
 # Only anterior part, not posterior: compact angular window.
 adv=(np.maximum(0,np.cos(t))**4 if fair else cp(np.sin(t/2)/np.sin(np.deg2rad(24 if macro else 15)/2)))
 # Actual mouth shallow profile relief only; mouth slit topology later.
 lip=(1.2*cp((Y-241)/6.0)-1.05*cp((Y-247)/3.5))*cp(X/17)*adv
 vtx[:,2]+=(nose*adv+lip)
 return vtx
# Distinct control-meridian chart with 32 angular samples; concentrated in the
# real center nose/eyelid region rather than across posterior. 25 longitudinal
# stations: add only crown/near nose/short underjaw and true corner support
# where the local curve bends. No subdivision pass for first inspection.
apos=np.deg2rad([0,5,10,18,27,38,49,62,75,90,105,120,130,145,162,180])
ang=np.r_[-apos[:0:-1],apos[0:-1]]
# Use positive t from -π..π excluded duplicate, order continuous. Additional
# semantic rows between large-curvature intervals, exact guide rows retained.
extra=({0:[.45],1:[.50],2:[.50],3:[.50],5:[.42],6:[.48],7:[.26,.49,.72],8:[.55],9:[.52],10:[.52],11:[.50],12:[.5],13:[.6],14:[.65]} if macro else {0:[.45],1:[.50],2:[.50],3:[.50],5:[.42],6:[.48],7:[.26,.49,.72],8:[.55],9:[.52],10:[.52],11:[.24,.56,.8],12:[.60],13:[.65]})
v=list(ss)
for i,ts in extra.items():v.extend(ss[i]+np.asarray(ts)*(ss[i+1]-ss[i]))
v=np.array(sorted(set(map(float,v))))
# one true crown pole; continuous shell (one real neck boundary after face).
Ppix=[[0.,40.,0.]];labels=['crown.pole'];row=[[]]
for j,t in enumerate(v[1:],1):
 a=eval_surface(t,ang);ids=[]
 for k,pt in enumerate(a):
  ids.append(len(Ppix));Ppix.append(pt.tolist());labels.append(f'carrier.station.{j}.meridian.{k}')
 row.append(ids)
Ppix=np.array(Ppix);P=np.c_[Ppix[:,0]*S,1.615+(175-Ppix[:,1])*S,Ppix[:,2]*S]
faces=[];regions=[]
n=len(ang)
for i in range(n):faces.append([0,row[1][(i+1)%n],row[1][i]]);regions.append('crown')
for j in range(1,len(row)-1):
 for i in range(n):
  k=(i+1)%n;faces.append([row[j][i],row[j][k],row[j+1][k],row[j+1][i]])
  th=(ang[i]+ang[k])/2 if i+1<n else np.pi
  station=(v[j]+v[j+1])/2;ix=max(0,min(len(key)-2,np.searchsorted(ss,station)-1))
  a=key[ix][0];regions.append(('anterior '+a) if abs(th)<np.deg2rad(75) else ('side/posterior '+a))
# Face winding checked by frontal actual normals. Use only one consistent
# orientation; surface can turn in physical space (front projection not
# enforced on posterior or underjaw).
Fs=[]
for f in faces:Fs.extend([[f[0],f[i],f[i+1]]for i in range(1,len(f)-1)])
F=np.array(Fs,int);Q=P[F];N=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);front=(Q.mean(1)[:,2]>.095)&(Q.mean(1)[:,1]>1.55)
if N[front,2].mean()<0:
 faces=[[f[0],*f[:0:-1]]for f in faces]
 F=np.array([[f[0],f[i],f[i+1]]for f in faces for i in range(1,len(f)-1)],int)
# Choose real lower twist diagonal per quad, maintaining physical boundary
# orientation. This is original low mesh, not hidden analytic normal field.
def score(t):
 a=P[np.array(t)];n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);l=np.linalg.norm(n,axis=1);
 if min(l)<1e-14:return -1e9
 n/=l[:,None];return float(n[0]@n[1])
F=[];r=[]
for f,g in zip(faces,regions):
 if len(f)==3:F.append(f);r.append(g);continue
 t0=[[f[0],f[1],f[2]],[f[0],f[2],f[3]]];t1=[[f[1],f[2],f[3]],[f[1],f[3],f[0]]]
 t=max([t0,t1],key=score);F.extend(t);r.extend([g]*2)
F=np.asarray(F,int)
if fair:
 # Lock actual earlier triangle diagonal choices, IDs and semantic regions.
 # This is a physical position-only comparison, not retessellation.
 frozen=json.loads((D/'continuous-base-macro-mesh.json').read_text())[0]
 assert frozen['labels']==labels and frozen['faces']==faces
 F=np.array(frozen['F'],int);r=frozen['triangleRegions']
P32=P.astype(np.float32).astype(float)
q=P32[F];N=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);ar=np.linalg.norm(N,axis=1);assert ar.min()>1e-12;N/=ar[:,None]
E=defaultdict(list)
for k,f in enumerate(F):
 for a,b in zip(f,np.roll(f,-1)):E[tuple(sorted([int(a),int(b)]))].append((k,int(a),int(b)))
assert all(len(x)<=2 and (len(x)!=2 or x[0][1]==x[1][2])for x in E.values())
bd=[z[0]for z in E.values()if len(z)==1];assert len(bd)==n
cross=exact(P32,F,np.ones(len(F),bool))
groups=defaultdict(list);worst=[]
for e,z in E.items():
 if len(z)==2:
  a,b=z[0][0],z[1][0];angle=float(np.degrees(np.arccos(np.clip(N[a]@N[b],-1,1))));groups['all'].append(angle)
  reg='anterior' if all(r[i].startswith('anterior')for i in (a,b))else 'other'
  groups[reg].append(angle)
  if r[a]==r[b]:groups[r[a]].append(angle)
  if angle>35:worst.append({'angle':angle,'labels':[labels[i]for i in e],'regions':[r[a],r[b]]})
worst.sort(key=lambda a:-a['angle'])
# Actual base has no eye/mouth openings intentionally; this is the continuous
# role surface to be shaped and only then modularized. True neck open rim.
part={'name':'Original continuous Willow common head base (before eye and mouth cuts)','P':P.tolist(),'F':F.tolist(),'faces':faces,'labels':labels,'triangleRegions':r}
result={'scope':'Original full continuous anatomical shell carrier before eye/ear/mouth geometry; no game geometry; actual source cameras separately estimated.',
'semanticControlGuideRows':len(key),'semanticMeridians':7,'controlTripletsExcludingCollapsedPole':(len(key)-1)*7+1,'actualSampleMeridians':n,'actualSampleStations':len(v),
'actualV':len(P),'actualPolygons':len(faces),'actualT':len(F),'neckBoundaryEdges':len(bd),'strictSelfCount':len(cross),'strictSelfPairs':cross.tolist(),'minimumActualTriangleArea':float(ar.min()/2),
'physicalDihedral':{k:{'edges':len(a),'p95Deg':float(np.quantile(a,.95)),'maxDeg':max(a)}for k,a in groups.items()},'highDihedralEdges':worst,
'cameraObservationSummary':{k:obs[k]for k in ('camera','residualMedianAbsPx','residualP95AbsPx','depthFamiliesPxEstimate')},'visualGate':'pending','macroSourceSupportAdjustment':macro,'localizedC2NoseChinFairing':fair}
(D/(stem+'-mesh.json')).write_text(json.dumps([part],indent=2)+'\n')
(D/(stem+'-receipt.json')).write_text(json.dumps(result,indent=2)+'\n')
print({k:result[k]for k in ('actualV','actualPolygons','actualT','neckBoundaryEdges','strictSelfCount','minimumActualTriangleArea')})
print('actual physical',['%s p95 %.2f max %.2f'%(k,a['p95Deg'],a['maxDeg']) for k,a in result['physicalDihedral'].items() if k in ('all','anterior','other')])
print('worst',worst[:5])
