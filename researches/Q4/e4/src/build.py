"""Locked Q4/e4 matched two-arm source-delta deformation and actual GLB export.
No held arc enters fit. Use identical analytic control basis, strip rebind,
bounds and animation times. Physical strict gate uses canonical Float64 routine.
"""
import hashlib,json,sys,os
from pathlib import Path
import numpy as np
from glb_io import GLB
ROOT=Path(os.environ['E4_REPO'])
sys.path.insert(0,str(ROOT/'base/qa'))
from strict_crossing_gate import exact,cross_exact
D=Path(__file__).resolve().parent
BASE=Path(os.environ['E4_BASE_GLB'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
assert sha(BASE)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
g=GLB(BASE);obs=json.loads((D/'observations.json').read_text());assert all(x['registrationEligible'] for x in obs['panels'])
# Source image left is negative world X. Control t runs nasal-to-temporal.
BN=[57,56];scale=1529.4117647058824;T=np.linspace(0,1,45);FT=np.array([.1,.5,.9]);HT=np.array([.2,.3,.4,.6,.7,.8])
F=[g.faces(i) for i in BN];P=[g.world(i) for i in BN];NP=[g.arr(g.prim(i)['attributes']['NORMAL']).astype(float) for i in BN];P0=[g.arr(g.prim(i)['attributes']['POSITION']).astype(float) for i in BN]
faceV=g.world(196);faceF=g.faces(196);faceT=faceV[faceF];a=faceT[:,0,:2];b=faceT[:,1,:2]-a;c=faceT[:,2,:2]-a;det=b[:,0]*c[:,1]-b[:,1]*c[:,0]
valid=np.abs(det)>1e-15;z0=faceT[:,0,2];zd1=faceT[:,1,2]-z0;zd2=faceT[:,2,2]-z0
# Project at real face triangles (frontmost intersection in actual rest world).
def surface(xy,a=a,b=b,c=c,det=det,valid=valid,z0=z0,zd1=zd1,zd2=zd2):
 v=xy[None,:,:]-a[:,None,:];u=np.divide(v[:,:,0]*c[:,None,1]-v[:,:,1]*c[:,None,0],det[:,None],out=np.zeros(v.shape[:2]),where=valid[:,None]);w=np.divide(b[:,None,0]*v[:,:,1]-b[:,None,1]*v[:,:,0],det[:,None],out=np.zeros(v.shape[:2]),where=valid[:,None])
 inside=valid[:,None]&(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7);z=z0[:,None]+u*zd1[:,None]+w*zd2[:,None];z=np.where(inside,z,-np.inf);result=z.max(0)
 if not np.isfinite(result).all():raise ValueError('brow escaped actual frontmost face chart')
 return result
def norm(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-20)
def centers(v):return v.reshape(45,3,3)[:,1]
def normals(v,f):
 t=v[f];q=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.zeros_like(v)
 for i in range(3):np.add.at(n,f[:,i],q)
 return norm(n)
old_res=[p[:,2]-surface(p[:,:2]) for p in P];print('baseline front depth residual mm:',[np.round(np.percentile(x,[0,10,50,90,100])*1000,4).tolist() for x in old_res],flush=True)
# Fixed generic comparator from prereg, t order nasal/mid/temporal.
G=[([0,0,0],[-.03,-.035,-.02]),([0,0,0],[-.10,-.15,-.09]),([-.035,-.015,0],[-.13,-.035,.05]),([-.025,-.015,0],[.10,.04,-.015]),([-.07,-.03,0],[.18,.09,-.02]),([.01,.015,.02],[-.21,-.25,-.17]),([-.03,-.015,0],[-.15,-.08,.015]),([0,0,0],[-.17,-.16,-.10]),([0,0,0],[-.06,-.03,.015])]
neutral=np.asarray(obs['neutralBrowSamples']);W=np.abs(neutral[:,0,0]-neutral[:,-1,0]);all_control={};arms={}
def control(A,k,e):
 if A=='generic':
  x,y=G[k];y=[.04,.025,0] if k==7 and e==1 else y
  d=np.column_stack([np.asarray(x)*[-1,1][e],y])*W[e]
 else:d=np.asarray(obs['panels'][k]['sourceDeltaPx'])[e,[1,5,9]]
 coeff=np.linalg.solve(np.column_stack([np.ones(3),FT,FT**2]),d)
 # Bound both components uniformly across whole continuous quadratic using
 # its endpoint/critical extrema: no clipping discontinuity between stations.
 peak=[]
 for j in range(2):
  c=coeff[:,j];ts=[0,1];r=-c[1]/(2*c[2]) if abs(c[2])>1e-14 else -1
  if 0<r<1:ts.append(r)
  peak.append(max(abs(c[0]+c[1]*t+c[2]*t*t) for t in ts))
 factor=np.minimum(1,.30*W[e]/np.maximum(1e-20,peak));coeff*=factor
 return coeff,{'unboundedThreePx':d.tolist(),'boundPx':float(.30*W[e]),'factor':factor.tolist(),'quadraticPx':coeff.tolist()}
def motion(e,coeff,q):
 p=P[e];old=centers(p);new=old.copy();d=np.column_stack([np.ones(45),T,T*T])@coeff*q;new[:,:2]+=d*np.array([1,-1])/scale
 # Preserve actual original cross-strip shape, rotate XY width by the
 # change in centerline tangent. Re-evaluate physical depth for all vertices.
 tangent0=norm(np.gradient(old[:,:2],axis=0));tangent1=norm(np.gradient(new[:,:2],axis=0));co=np.sum(tangent0*tangent1,axis=1);si=tangent0[:,0]*tangent1[:,1]-tangent0[:,1]*tangent1[:,0]
 rel=p.reshape(45,3,3)[:,:,:2]-old[:,None,:2];xx=rel[:,:,0]*co[:,None]-rel[:,:,1]*si[:,None];yy=rel[:,:,0]*si[:,None]+rel[:,:,1]*co[:,None]
 xy=(new[:,None,:2]+np.stack([xx,yy],axis=-1)).reshape(-1,2);z=surface(xy)+old_res[e]
 return np.column_stack([xy,z])
for A in ['generic','personal']:
 cc=[];row=[]
 for k in range(9):
  c,r=zip(*(control(A,k,e) for e in range(2)));cc.append(c);row.append(r)
 all_control[A]=row;arms[A]=cc
# Actual body and hair remain untouched. Primary bare geometry audit excludes
# hidden hair and temporal roots, but logs separate rest hair interactions.
static={}
for i,n in enumerate(g.j['nodes']):
 if i in BN or 'mesh' not in n:continue
 pp=g.world(i);ff=g.faces(i);lo=pp.min(0);hi=pp.max(0)
 if np.any(hi<[P[0][:,0].min()-.025,1.52,.04]) or np.any(lo>[P[1][:,0].max()+.025,1.59,.13]):continue
 static[i]=(n.get('name',''),pp,ff,pp[ff].min(1),pp[ff].max(1))
print('nearby actual primitive roster:',[(i,v[0],len(v[2])) for i,v in static.items()],flush=True)
def physical(v,e,old=False):
 ff=F[e];tri=v[ff];tri0=P[e][ff]
 area=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);oldarea=np.cross(tri0[:,1]-tri0[:,0],tri0[:,2]-tri0[:,0]);n=np.linalg.norm(area,axis=1)
 if np.any(n<1e-16) or np.any(area[:,2]*oldarea[:,2]<=0):shape=['degenerate_or_projected_flip']
 else:shape=[]
 counts={};ids={}
 for i,(name,pp,f,lo,hi) in static.items():
  sel=((hi>=v.min(0))&(lo<=v.max(0))).all(1)
  if not sel.any():continue
  c=cross_exact(v,ff,pp,f,selected_b=sel);counts[str(i)]=len(c);ids[str(i)]=c.tolist()
 selfc=exact(v,ff,np.ones(len(ff),bool));clearance=v[:,2]-surface(v[:,:2])
 return {'minPhysicalAreaM2':float(n.min()/2),'minNormalDot':float(np.min(np.sum(norm(area)*norm(oldarea),axis=1))),'shapeFailures':shape,'selfPairs':selfc.tolist(),'crossPairs':ids,'crossCounts':counts,'frontmostSkinVertexDepthResidualMm':[float(x*1000) for x in np.percentile(clearance,[0,50,100])]}
base_audit=[physical(p,e) for e,p in enumerate(P)]
def added(r,e):
 bas=base_audit[e];return {i:[v for v in x if v not in bas['crossPairs'].get(i,[])] for i,x in r['crossPairs'].items() if any(v not in bas['crossPairs'].get(i,[]) for v in x)}
# First fixed linear path test (actual physical q=.25,.5,.75). Quarter
# knots are applied consistently to both arms only if linear path contacts face.
pre=[]
for A in arms:
 for k,c in enumerate(arms[A]):
  for e in range(2):
   target=motion(e,c[e],1)
   for q in [.25,.5,.75]:
    v=(1-q)*P[e]+q*target;r=physical(v,e);add=added(r,e)
    pre.append({'arm':A,'expression':obs['panels'][k]['id'],'eye':e,'q':q,'newFaceCross':len(add.get('196',[])),'clearanceMinMm':r['frontmostSkinVertexDepthResidualMm'][0]})
four=any(r['newFaceCross']>0 for r in pre);knots=[.25,.5,.75,1] if four else [1.];print('single linear path new face contact rows',sum(r['newFaceCross']>0 for r in pre),'-> knots',knots,flush=True)
save(D/'linear-path-precheck.json',{'baseline':base_audit,'rows':pre,'quarterKnotsRequired':four})
# Actual append P/N deltas; retain base P/N exactly and original animation.
out={}
for A in arms:
 h=GLB(BASE);steps=len(knots);K=steps*9;rows=[];targets=[[],[]];controls=[]
 for e,i in enumerate(BN):
  prim=h.prim(i);mesh=h.j['meshes'][h.j['nodes'][i]['mesh']];prim['targets']=[];mesh['weights']=[0.]*K;mesh.setdefault('extras',{})['targetNames']=[f'Q4e4_{z["id"]}_{s:g}' for z in obs['panels'] for s in knots]
  for k,c in enumerate(arms[A]):
   for s in knots:
    v=motion(e,c[e],s);local=h.local(i,v);d=(local-P0[e]).astype('<f4');nn=normals(local,F[e]);dn=(nn-NP[e]).astype('<f4')
    prim['targets'].append({'POSITION':h.add(d,'VEC3',34962),'NORMAL':h.add(dn,'VEC3',34962)})
    targets[e].append(v)
 # Nine regular clips, each actual neutral→target→neutral (1s). Piecewise
 # standard linear weight interpolation, no alpha or mesh replacement.
 times=np.array([0]+[.5*s for s in knots]+[1.],dtype=np.float32)
 for k,z in enumerate(obs['panels']):
  weight=np.zeros((len(times),K),np.float32)
  for n in range(steps):weight[n+1,k*steps+n]=1
  a=h.add(times,'SCALAR');b=h.add(weight.ravel(),'SCALAR')
  h.j['animations'].append({'name':f'Q4e4_{z["id"]}','samplers':[{'input':a,'output':b,'interpolation':'LINEAR'}],'channels':[{'sampler':0,'target':{'node':int(i),'path':'weights'}} for i in BN]})
 path=D/f'{A}.glb';h.write(path);r=GLB(path)
 assert r.b[:g.old]==g.b and r.j['animations'][:29]==g.j['animations'] and r.j['nodes']==g.j['nodes']
 # Decode actual Float32 target series; test knots & midpoint of every
 # segment, not only authoring arrays; explicit sample limitation.
 Q=sorted(set([0,1,.25,.5,.75]+[float((a+b)/2) for a,b in zip([0]+knots[:-1],knots)]))
 for k,z in enumerate(obs['panels']):
  rr={'id':z['id'],'eyes':[]};tar=np.asarray(z['sourceDeltaPx'])
  for e,i in enumerate(BN):
   pr=r.prim(i);pbase=r.arr(pr['attributes']['POSITION']).astype(float);kps=[pbase]+[pbase+r.arr(pr['targets'][k*steps+l]['POSITION']).astype(float) for l in range(steps)]
   checks=[]
   for q in Q:
    t=np.searchsorted(knots,q,side='left');t=min(t,steps-1);k0=([0]+knots)[t];k1=knots[t];m=(q-k0)/(k1-k0)
    v=r.world(i,(1-m)*kps[t]+m*kps[t+1]);a=physical(v,e);a['q']=q;a['newCrossPairs']=added(a,e);checks.append(a)
   v=r.world(i,kps[-1]);d=(centers(v)[:,:2]-centers(P[e])[:,:2])*np.array([scale,-scale]);pred=np.column_stack([np.interp(np.linspace(0,1,11),T,d[:,c]) for c in range(2)])
   # Only visible measured points (>=2 dark pixels) in both source and target.
   eligible=(np.asarray(z['rawBrowSamples'])[e,:,2]>=2)&(neutral[e,:,2]>=2)
   err=np.linalg.norm(pred-tar[e],axis=1);train=np.array([1,5,9]);held=np.array([2,3,4,6,7,8])
   rr['eyes'].append({'node':i,'predictedDeltaPx':pred.tolist(),'visibleMask':eligible.tolist(),'fitErrorsPx':err[train[eligible[train]]].tolist(),'heldErrorsPx':err[held[eligible[held]]].tolist(),'checks':checks})
  rows.append(rr)
 out[A]={'sha256':sha(path),'bytes':path.stat().st_size,'morphTargetsPerBrow':K,'sampleWeights':Q,'newClipNames':[z['name'] for z in r.j['animations'][29:]],'rows':rows}
 print(A,'sha',out[A]['sha256'],'knots',K,'held mean',np.mean([x for r in rows for e in r['eyes'] for x in e['heldErrorsPx']]),flush=True)
save(D/'fit-receipt.json',{'scope':'actual decoded glTF physical neutral-anchored brow motion, matched controls; strict only sampled states, not swept; hair hidden in main render but actual nearby original hair contact rows retained separately','baseSha256':sha(BASE),'control':all_control,'quarterKnots':knots,'baseAudit':base_audit,'staticNearby':{str(i):v[0] for i,v in static.items()},'arms':out,'observationSha256':sha(D/'observations.json')})
