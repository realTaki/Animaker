"""Fresh independent Manju contiguous head cage from actual historical source
profile/outline guide. No legacy face P/I copied, no carrier graft/collar.
Original smooth global section chart with coherent cosine depth, separate
narrow nasal ridge and true angle-varying 3D jaw/throat stations.
This is a head-only art/physical candidate, not a migrated rig."""
from pathlib import Path
import json,collections,hashlib,sys
import numpy as np
from scipy.interpolate import PchipInterpolator,CubicSpline,BSpline
from PIL import Image
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parents[1]/'base/qa'))
from strict_crossing_gate import exact
guide=json.loads((D/'coarse-guide.json').read_text());c=json.loads((D/'m3-carrier-receipt.json').read_text());obs=json.loads((D/'registered-cameras.json').read_text())
# Q7 real coarse observations provide global width and occiput only, not
# measured source depth. Shared depth origin from prior actual registration.
gy=np.array(guide['curvesRawY']);curve=np.array(guide['curves']).T;G=PchipInterpolator(gy,curve,axis=0);C=BSpline(np.array(c['centerSplineKnots']),np.array(c['coefficientsH']),3);z0=1.4094935442803376/264;NasalAmp=c['noseAmpH']
# Single smooth front→rear depth family. A cosine-squared term controls
# position of maximal width while preserving a continuous tangent at either
# side. This avoids independent front/back loft seams.
def ramp(x,a,b):
 q=np.clip((x-a)/(b-a),0,1);return q*q*q*(10+q*(-15+6*q))
def section(y,theta):
 raw=np.clip((1-np.asarray(y))*528,0,gy[-1]);m=G(raw);w,f,b,middle,p=m.transpose() if m.ndim==1 else np.moveaxis(m,-1,0)
 w=w/528;f=f/528+z0;b=b/528+z0
 # Source central nose profile did not imply every cheek at that height
 # follows the same reach. Preserve a smooth base and a local ridge.
 u=ramp(y,.105,.15)*(1-ramp(y,.53,.66));f=(1-u)*f+u*C(np.clip(y,.100001,.669999))
 middle=np.clip(middle,.43,.715);mid=b+(f-b)*middle;co=np.cos(theta);si=np.sin(theta);A=(f-b)/2;B=(f+b)/2-mid
 x=w*si;z=mid+A*co+B*co*co
 local=NasalAmp*np.exp(-((np.asarray(y)-.235)/.033)**2-(x/.055)**2)*ramp(co,0,.65)
 z=z+local
 return np.stack([x,np.broadcast_to(y,np.shape(x)),z],axis=-1)
# Denser front orbit/nose and lateral ear domain; sparse rear cranial grid.
# Same original control vertices used across rows, no separate patches.
deg=np.unique(np.r_[np.arange(0,360,10),np.array([-7,-4,4,7,15,25,35,45,55,65,75,85,95,105,115,245,255,265,275,285,295,305,315,325,335,345,350,353,356])%360])
theta=np.deg2rad(np.sort(deg));M=len(theta)
# Crown→lower cheek source guide; true closed pole, source neck unknown
# below collar. Source skull scale preserved in H.
rows=[.997,.991,.981,.967,.947,.921,.89,.852,.808,.76,.71,.66,.61,.56,.51,.465,.425,.39,.355,.32,.285,.255,.225,.195,.17,.145]
R=[section(np.full(M,y),theta)for y in rows]
# Smooth pole closure: at top, guide has a small finite width because crop
# mask samples first nonempty row. Make true pole with monotone physical cap.
pole=np.array([0.,1.,(curve[0,1]+curve[0,2])/(2*528)+z0])
for i,y in enumerate(rows[:5]):
 t=(1-y)/.055;w=ramp(t,0,1)**.5
 # guide provides physical extent; near crown enforce circular cap radius
 # approximated from observed row .947, not an extra flat disk.
 q=R[i].copy();rad=np.sqrt(max(0,t))*np.max(abs(R[4][:,0]));R[i][:,0]=rad*np.sin(theta);R[i][:,2]=pole[2]+(q[:,2]-pole[2])*min(1,w)
# Semantic 3D jaw floor/submandibular transition. Each source-driven station
# has angle-varying Y and physically distinct anterior/back depth, rather
# than applying a single y-ring front squeeze to the entire cheek.
co=np.cos(theta);side=np.sin(theta)**2;rear=(1-co)/2;fwd=(1+co)/2
j1=.078+.042*rear
j2=.006+.085*rear
R1=section(j1,theta);R2=section(j2,theta)
# Source actual front chin reaches past the throat. Preserve forward chin
# reach while neck derives visible source width/depth and formal root scale.
# Since guide ends before collar, use explicitly inferred anatomy below
# last visible source contours, not claim exact observed neck.
def neck(y,w,front,back):
 u=np.cos(theta);s=np.sin(theta);m=(front+back)/2
 return np.c_[w*s,np.broadcast_to(y,(M,)),m+(front-back)/2*u]
th=neck(-.045+.026*rear,.108,.115,-.145)
floor=.48*R2+.52*th;floor[:,1]=.000+.050*rear
car=[R[-1],R1,R2,floor,th,neck(-.085,.107,.111,-.148),neck(-.17,.113,.120,-.150),neck(-.27,.137,.139,-.153),neck(-.465,.20,.181,-.154)]
# Interpolate all lower 3D stations with centripetal-ish independent actual
# arc-length meridians, same semantic station identity across angles.
out=[[]for _ in range((len(car)-1)*2)]
for k in range(M):
 p=np.array([q[k]for q in car]);t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
 # monotone coordinate piecewise cubic along arclength prevents lower-neck
 # transverse overshoot; landmark stations retained exact.
 s=PchipInterpolator(t,p,axis=0);ts=[]
 for i in range(len(t)-1):ts.extend([(t[i]+t[i+1])/2,t[i+1]])
 for i,v in enumerate(s(np.array(ts))):out[i].append(v)
R.extend([np.array(x)for x in out])
# Original integrated ear semantic shaping on the same side domain, root
# taper equals zero near surrounding skin. Actual drawn ear approximations
# sourced from front/side crop positions, provisional sculpt (not a pasted
# accessory or claimed full helix reconstruction).
for q in R:
 x,y,z=q.T;ax=abs(x)
 # Ear outer center source around y=.31H, z≈-.045H; asymmetric D support.
 u=(y-.305)/.117;v=(z+.047-.014*u)/.077;rho=np.sqrt(u*u+v*v)
 sideW=ramp(ax,.23,.33)*(1-ramp(abs(np.cos(theta)),.28,.48))
 root=ramp(1-rho,0,.42)
 rim=.015*np.exp(-((rho-.64)/.17)**2)*ramp(1-rho,0,.14)
 concha=.020*np.exp(-((u+.16)**2+(v-.05)**2)/.19)*root
 q[:,0]+=np.sign(x)*sideW*(.054*root+rim-concha)
# Connected original control mesh. True quad faces around all non-pole rows,
# no collapsed duplicate pole or repeated rim vertex.
P=np.vstack([pole,*R]);faces=[];lowFaces=[]
for j in range(M):
 a=1+j;b=1+(j+1)%M;faces.append([0,a,b]);lowFaces.append([0,a,b])
for i in range(len(R)-1):
 a=1+i*M;b=a+M
 for j in range(M):
  k=(j+1)%M;Q=[a+j,b+j,b+k,a+k];lowFaces.append(Q);faces.extend([[Q[0],Q[1],Q[2]],[Q[0],Q[2],Q[3]]])
I=np.array(faces,int);P=P.astype(np.float32).astype(float)
# Verify actual geometry before any aperture generation.
def edge_map(F):
 E=collections.defaultdict(list)
 for t in F:
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
 return E
E=edge_map(I);bnd=sum(len(t)==1 for t in E.values());bad=sum(len(t)>2 or len(t)==2 and t[0]!=t[1][::-1]for t in E.values())
q=P[I];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);a=np.linalg.norm(n,axis=1);strict=exact(P,I,np.ones(len(I),bool))
r={'scope':'Fresh original Manju source-guide contiguous global shape, explicit lower anatomical stations, physically integrated provisional ear root sculpt, continuous before source-derived shallow eye aperture cut. No legacy face or rig reuse; approximate fixed source camera only, lower neck hidden inferred.','sourceGuideSHA':hashlib.sha256((D/'coarse-guide.json').read_bytes()).hexdigest(),'sourceDepthSplineReceiptSHA':hashlib.sha256((D/'m3-carrier-receipt.json').read_bytes()).hexdigest(),'aroundSemanticStations':M,'longitudinalStations':len(R),'controlVertices':len(P),'originalPolygonFaces':len(lowFaces),'actualTriangles':len(I),'boundaryEdges':bnd,'badEdges':bad,'degenerateFaces':int((a<=1e-12).sum()),'strictCrossings':len(strict),'strictPairExamples':strict[:16].tolist(),'minArea2H':float(a.min()),'xzyBounds':[P.min(0).tolist(),P.max(0).tolist()]}
(D/'m5-carrier-receipt.json').write_text(json.dumps(r,indent=2)+'\n');np.savez_compressed(D/'m5-carrier.npz',P=P,F=I)
(D/'m5-low-cage.json').write_text(json.dumps({'vertices':P.tolist(),'faces':lowFaces,'semanticThetaDegrees':np.rad2deg(theta).tolist(),'sourceGuide':r['sourceGuideSHA'],'sourceProfile':r['sourceDepthSplineReceiptSHA']},separators=(',',':')))
print(json.dumps(r,indent=2),flush=True)
