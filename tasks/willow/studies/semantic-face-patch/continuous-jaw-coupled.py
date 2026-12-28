#!/usr/bin/env python3
"""One coupled spatial lower-face carrier solve with frozen real source cameras.
Primary observed data: 2D moving silhouette contours on real historical source
images, comparing geometric outline *polylines*, not same-row correspondence
at the chin/neck extrema switch. Secondary weak Q7/e3 raw-pixel coarse-envelope
support only where agrees with same registered actual source. Physical
dihedral/shape regularization on existing low carrier, same topology/budget.
No new camera fit, no dense Q7 Head, no hidden asset geometry, no new e.
"""
import os
from pathlib import Path
from collections import defaultdict
import ast,hashlib,copy,struct,sys,json,time
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline,PchipInterpolator
from scipy.optimize import least_squares
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(BASE/'dist/face-semantic-study')))
sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
S=.414/350;W,H=280,350;frames=[0,50,80,140,190,210]
oldstem='continuous-broad-orbit-full';stem='continuous-jaw-coupled';base=json.loads((D/'continuous-base-local-c1-mesh.json').read_text())[0]
old=json.loads((D/(oldstem+'-mesh.json')).read_text());orig=json.loads((D/'continuous-face-features-mesh.json').read_text())[0]
guide=json.loads((D/'continuous-jaw-q7e3-coarse-guide.json').read_text())
cams=json.loads((D/'continuous-base-source-observations.json').read_text())['camera']
# Import only pure reusable actual previous script functions, not side effects.
tree=ast.parse(Path(__file__).with_name('continuous-jaw-meridians.py').read_text())
for name in ('mapping','norm','weld','edges','facet','parse'):
 f=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==name)
 exec(compile(ast.Module(body=[f],type_ignores=[]),'<existing actual carrier functions>','exec'),globals())
P0=np.asarray(base['P'],np.float32).astype(float);F0=np.asarray(base['F'],int)
skin0=np.asarray(orig['P'],np.float32).astype(float);skin=np.asarray(old[0]['P'],np.float32).astype(float);Fskin=np.asarray(old[0]['F'],int)
P=P0.copy();ix={tuple(q):i for i,q in enumerate(skin0)}
for i,q in enumerate(P0):
 if tuple(q)in ix:P[i]=skin[ix[tuple(q)]]
PC2=np.asarray(json.loads((D/'continuous-jaw-meridians-carrier.json').read_text())[0]['P'],np.float32).astype(float)
deltaC2=PC2-P
assert np.array_equal(PC2[:1+20*30],P[:1+20*30]) and np.array_equal(PC2[1+28*30:],P[1+28*30:])
si,sw=mapping(P0,F0,skin0)
# 18 named broad spatial 3D guide controls: three longitudinal *physical
# arc-length* stations per meridian, smooth clamped ends at actual row20
# and neck base row31. One alpha retains the earlier C2 redistribution as
# a possible starting basis, not a prior absolute necessity.
apos=np.deg2rad([0,5,10,18,27,38,49,62,75,90,105,120,130,145,162,180]);theta=np.r_[-apos[:0:-1],apos[0:-1]]
rows=P[1:].reshape(31,30,3);b=np.zeros((931,3,19));b[:,:,0]=deltaC2
cs=CubicSpline([0,.22,.55,.82,1],np.vstack([np.zeros(3),np.eye(3),np.zeros(3)]),axis=0,bc_type=((1,np.zeros(3)),(1,np.zeros(3))))
controlNames=['C2_redistribution_weight']+[f'{n}.{s}'for n in ('lowerJaw','submandibular','upperNeck')for s in ('width','frontReach','rearReach','frontDown','sideDown','rearDown')]
for j,a in enumerate(theta):
 path=rows[19:,j];t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))];t/=t[-1];bv=cs(t);bv[0]=0;bv[-1]=0
 f=(.5+.5*np.cos(a))**2;r=(.5-.5*np.cos(a))**2;side=np.sin(a)**2
 dirs=np.array([[np.sin(a),0,0],[0,0,f],[0,0,-r],[0,-f,0],[0,-side,0],[0,-r,0]],float).T
 for k in range(3):
  for i,val in enumerate(bv[:,k]):b[1+(19+i)*30+j,:,1+6*k:1+6*k+6]=S*val*dirs
assert not np.any(b[:1+20*30])and not np.any(b[1+30*30:])
BS=(b[si]*sw[:,:,None,None]).sum(1)
# All shared actual ear/lip/eye edges remain exact independent of q.
K={tuple(q):i for i,q in enumerate(skin)};fixed=set()
for part in old[1:11]:
 for q in np.asarray(part['P'],np.float32).astype(float):
  if tuple(q)in K:fixed.add(K[tuple(q)])
assert np.max(abs(BS[list(fixed)]))<1e-15
BS[list(fixed)]=0
# Build actual edge list of physical assembly (not low carrier through missing
# eye/mouth/ear). Duplicate shared edges do not alter true extrema.
allP=[skin];allB=[BS];allE=[]
for j,part in enumerate(old[:11]):
 A=np.asarray(part['P'],np.float32).astype(float);F=np.asarray(part['F'],int)
 if j==0:offset=0
 else:offset=sum(len(q)for q in allP);allP.append(A);allB.append(np.zeros((len(A),3,len(controlNames))))
 allE.extend([(a+offset,c+offset)for a,c in edges(F)])
V=np.vstack(allP);DB=np.vstack(allB);E=np.asarray(allE,int)
# Preselect only actual physical edges whose possible y motion can intersect
# the lower source rows. Generous 12px support respects all bounded controls.
ybase=175-(V[:,1]-1.615)/S;mk=(ybase[E].max(1)>=231)&(ybase[E].min(1)<=337);E=E[mk]
Y=np.arange(244,324,1,dtype=float);sample=np.arange(0,len(Y),2)
a=np.deg2rad([cams[str(f)]['yaw']for f in frames]);cos=np.cos(a);sin=np.sin(a);shift=np.array([140+cams[str(f)]['shiftX']for f in frames])
M=[np.asarray(Image.open(D/f'base-source-mask-f{f}.png'))>128 for f in frames]
source=np.asarray([[[np.flatnonzero(m[int(y)]).min()-.0,np.flatnonzero(m[int(y)]).max()+1.]for y in Y]for m in M])
# Restore the original source guide's raw units using independently known
# role image registration. One shared Z translation from upper head only;
# no per-view alignment, no use of Q7 fitted yaws/shifts. The guide stops
# before the lower neck because its original crop kept only 465 raw rows.
rscale=250/460;vy=40+(guide['rawF0CrownRow']-52)*rscale;A=np.asarray(guide['actualCurveSamples'],float)
sp=PchipInterpolator(A[:,0],A[:,1:],axis=0,extrapolate=False);phi=np.linspace(0,2*np.pi,361)
def gproject(row,off=0):
 raw=(np.asarray(row)-vy)/rscale;w,f,z,c,p,r=sp(raw).T
 co=np.sign(np.cos(phi))*abs(np.cos(phi))**p[:,None];si=np.sign(np.sin(phi))*abs(np.sin(phi))**p[:,None]
 x=w[:,None]*si;mid=z+(f-z)*c;z=mid[:,None]+np.where(co>0,(f-mid)[:,None],(mid-z)[:,None])*co
 # exact same original Q7 separate nose ridge effect at center only.
 x=np.c_[x,np.zeros(len(x))]*rscale;z=np.c_[z,f+r]*rscale+off
 res=x[None]*cos[:,None,None]-z[None]*sin[:,None,None]+shift[:,None,None]
 return np.stack([np.min(res,2),np.max(res,2)],axis=2)
Uy=np.arange(55,151,2);Ug=gproject(Uy)
allOff=[];viewOff={}
for j in (1,2,4,5):
 m=M[j];u=np.array([(np.flatnonzero(m[y]).min()+np.flatnonzero(m[y]).max()+1)/2 for y in Uy])
 v=(Ug[j].mean(1)-u)/sin[j];allOff+=v.tolist();viewOff[str(frames[j])]={'medianPx':float(np.median(v)),'p10p90Px':np.quantile(v,[.1,.9]).tolist()}
off=float(np.median(allOff));g=gproject(Y,off)
# Source agrees with guide and guide covers y<=291.6. All other guide
# residuals explicitly excluded rather than inventing neck shape.
use=np.isfinite(g)&(abs(g-source)<=4.)
sourcePriorCount=int(use.sum());assert sourcePriorCount>0
# Actual moving outline from continuous intersections of physical edges with
# each source scanline: extrema in each calibrated level view. This is exact
# continuous projected support, NOT an association to the same 3D vertex.
def outline(q):
 p=V+np.einsum('vck,k->vc',DB,q);y=175-(p[:,1]-1.615)/S;x=p[:,0]/S;z=p[:,2]/S
 e0,e1=E.T;ya,yb=y[e0],y[e1];den=yb-ya
 valid=(Y[:,None]>=np.minimum(ya,yb)-1e-9)&(Y[:,None]<=np.maximum(ya,yb)+1e-9)&(abs(den)>1e-9)
 t=(Y[:,None]-ya)/np.where(abs(den)>1e-9,den,1)
 X=x[e0]+t*(x[e1]-x[e0]);Z=z[e0]+t*(z[e1]-z[e0])
 U=X[None]*cos[:,None,None]-Z[None]*sin[:,None,None]+shift[:,None,None]
 lo=np.where(valid[None],U,np.inf).min(2);hi=np.where(valid[None],U,-np.inf).max(2)
 return np.stack([lo,hi],axis=2)
def poly_distance(q,k):
 # 2D distances to neighboring actual line segments, including a physical
 # support transition between close y rows at the chin/neck notch.
 A,B=k[:-1],k[1:];d=B-A
 u=np.clip(((q[:,None]-A)*d).sum(2)/np.maximum((d*d).sum(1),1e-12),0,1)
 return np.sqrt(np.maximum(1e-14,((q[:,None]-A-u[:,:,None]*d)**2).sum(2).min(1)))
def robust(d,delta=3.):
 return np.sqrt(2*delta*(np.sqrt(d*d+delta*delta)-delta)+1e-14)
# Actual lower carrier face pairs; regularize geometric facet normals, not
# stored normals or shade. Exclude intentional ear/eye/mouth openings.
lo=[t for edge,ts in edges(F0).items()if len(ts)==2 and min(edge)>=1+19*30 and max(edge)<1+30*30 for t in [[ts[0][0],ts[1][0]]]]
ee=np.asarray(lo,int);Nold,aa=facet(P,F0)
oldAngle=np.degrees(np.arccos(np.clip(np.sum(Nold[ee[:,0]]*Nold[ee[:,1]],1),-1,1)))
Q0=np.r_[1.,np.zeros(18)];reg=np.array([1.0,1.0,1.0,.45,1.0,1.0])
calls=0
def terms(q):
 global calls;calls+=1
 m=outline(q);out=[]
 for j in range(len(frames)):
  for k in (0,1):
   ss=np.c_[source[j,:,k],Y];pp=np.c_[m[j,:,k],Y]
   d=np.r_[poly_distance(ss[sample],pp),poly_distance(pp[sample],ss)]
   out.append(robust(d)*np.sqrt(reg[j]/len(d)/12))
 guideResidual=robust((m-g)[use])*.23/np.sqrt(sourcePriorCount)
 C=P+np.einsum('vck,k->vc',b,q);n,l=facet(C,F0);ang=np.degrees(np.arccos(np.clip(np.sum(n[ee[:,0]]*n[ee[:,1]],1),-1,1)))
 # Explicit fold/angle regressions plus area/orientation. The source support
 # remains data, smoothness is a separate regularizer, no topology waiver.
 fold=2.1*np.maximum(ang-27,0)/10/np.sqrt(len(ang))
 worse=1.25*np.maximum(ang-oldAngle-8,0)/8/np.sqrt(len(ang))
 ctrl=.085*q[1:];alpha=np.array([.18*(q[0]-1)])
 # Source front visible chin tip approximately v289; actual front center
 # lower-face physical support kept softly near source, not an exact scan.
 cy=175-(C[1+(np.arange(21,25))*30+15,1]-1.615)/S
 chin=np.array([.28*(cy.max()-289.)])
 return np.concatenate([*out,guideResidual,fold,worse,ctrl,alpha,chin])
def diagnose(q):
 m=outline(q);n,_=facet(P+np.einsum('vck,k->vc',b,q),F0);a=np.degrees(np.arccos(np.clip(np.sum(n[ee[:,0]]*n[ee[:,1]],1),-1,1)))
 ds={}
 for j,f in enumerate(frames):
  errors=[]
  for k in (0,1):
   ss=np.c_[source[j,:,k],Y];pp=np.c_[m[j,:,k],Y];errors.extend(poly_distance(ss,pp));errors.extend(poly_distance(pp,ss))
  ds[f]={'symmetricContourDistanceMeanPx':float(np.mean(errors)),'p95Px':float(np.quantile(errors,.95))}
 return {'sourceActualContour':ds,'lowerTrueNormalAngleP95':float(np.quantile(a,.95)),'lowerTrueMaxNormalAngle':float(a.max()),'over40Count':int((a>40).sum()),'overOldPlus10':int(((a-oldAngle)>10).sum()),'guideAbsoluteMeanWhereQualifiedPx':float(abs((m-g)[use]).mean())}
assert np.isfinite(terms(Q0)).all()
t=time.monotonic();fit=least_squares(terms,Q0,bounds=(np.r_[0.,np.full(18,-4.5)],np.r_[1.25,np.full(18,4.5)]),max_nfev=32,ftol=1e-6,xtol=1e-6,gtol=1e-6,x_scale='jac')
r={'scope':'One actual coupled original lower carrier fit using frozen historical source silhouette polylines + weak compatible upstream Q7/e3 outline guide + genuine physical angle regularization. No held source, no new camera or dense head; visual and strict check separate.',
'guideSha256':hashlib.sha256((D/'continuous-jaw-q7e3-coarse-guide.json').read_bytes()).hexdigest(),'guideTransform':{'roleRawScale':rscale,'rawCrownRoleY':vy,'oneSharedZOriginPx':off,'perViewRequiredOffsetDiagnostic':viewOff,'originalGuidedYRange':[vy,vy+(guide['sourceKeptHeightRawPx']-1)*rscale],'weakCompatibleObservationRows':sourcePriorCount,'guideResidualWeight':.23},
'controls':dict(zip(controlNames,map(float,fit.x))),'fitSuccessReported':bool(fit.success),'nfev':int(fit.nfev),'actualFunctionCalls':calls,'cost':float(fit.cost),'runtimeSec':float(time.monotonic()-t),'old':diagnose(np.zeros(19)),'C2initial':diagnose(Q0),'new':diagnose(fit.x)}
# Actual physical geometry independent of appearance: transfer original
# low-carrier delta to exact prior skin parent facets. Float32 true freeze.
C=(P+np.einsum('vck,k->vc',b,fit.x)).astype(np.float32).astype(float);delta=C-P;S1=(skin+(delta[si]*sw[:,:,None]).sum(1)).astype(np.float32);assert np.array_equal(S1[list(fixed)],skin[list(fixed)])
md=np.any(delta!=0,axis=1);mv=np.unique(F0[np.any(md[F0],axis=1)]);nm=np.zeros(len(P),bool);nm[mv]=True
N1=(norm(C,F0)[si]*sw[:,:,None]).sum(1);N1/=np.linalg.norm(N1,axis=1)[:,None];oldN=np.asarray(old[0]['N'],np.float32);N1[~np.any(nm[si],axis=1)]=oldN[~np.any(nm[si],axis=1)];N1[list(fixed)]=oldN[list(fixed)];N1=N1.astype(np.float32)
p=copy.deepcopy(old);p[0]['P']=S1.tolist();p[0]['N']=N1.tolist()
X,I=weld(p[:11]);Z,J=weld(p);X0,I0=weld(old[:11]);assert np.array_equal(I,I0)
q,l=facet(X0,I);n,m=facet(X,I);dot=(q*n).sum(1);seam=edges(I);bd=sum(len(t)==1 for t in seam.values());bad=sum(len(t)>2 or(len(t)==2 and t[0][1:]!=t[1][1:][::-1])for t in seam.values())
st=exact(X,I,np.ones(len(I),bool));sta=exact(Z,J,np.ones(len(J),bool))
r['physical']={'weldedV':len(X),'T':len(I),'neckBoundary':bd,'badEdges':bad,'strictPhysicalPairs':st.tolist(),'strictIncludingPigmentPairs':sta.tolist(),'minFacetDot':float(dot.min()),'minAreaRatio':float((m/l).min()),'maxCarrierMoveMm':float(np.linalg.norm(delta,axis=1).max()*1000),'changedSkinP':int(np.any(S1!=skin,axis=1).sum()),'changedSkinN':int(np.any(N1!=oldN,axis=1).sum()),'sharedRimExact':len(fixed),'allOtherPartsExact':p[1:]==old[1:]}
(D/(stem+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');(D/(stem+'-mesh.json')).write_text(json.dumps(p,indent=2)+'\n')
print(json.dumps(r,indent=2),flush=True)
assert len(st)==len(sta)==0 and bad==0 and bd==30 and dot.min()>.5 and (m/l).min()>.1, 'REJECT strict physical: no full GLB'
raw=(D/(oldstem+'.glb')).read_bytes();g,buf=parse(raw);buf=bytearray(buf);pr=g['meshes'][0]['primitives'][0]
for sem,key in [('POSITION','P'),('NORMAL','N')]:
 ai=pr['attributes'][sem];ac=g['accessors'][ai];vw=g['bufferViews'][ac['bufferView']];v=np.ndarray((ac['count'],3),dtype='<f4',buffer=buf,offset=vw.get('byteOffset',0)+ac.get('byteOffset',0),strides=(vw.get('byteStride',12),4));assert np.array_equal(v,np.asarray(old[0][key],np.float32));u=np.asarray(p[0][key],np.float32);v[:]=u
 if 'min'in ac:ac['min']=u.min(0).tolist()
 if 'max'in ac:ac['max']=u.max(0).tolist()
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
blob=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(buf),0x004E4942)+buf
(D/(stem+'.glb')).write_bytes(blob);r['actualGlbSha256']=hashlib.sha256(blob).hexdigest();(D/(stem+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');print('actualCandidateGLB',r['actualGlbSha256'])
