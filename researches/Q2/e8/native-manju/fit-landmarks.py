"""One matched manual/HRNet actual source observation fit on the already frozen
original visible Manju native template. Only semantic geometric controls and
fixed camera. No hidden targets/3D truth/held feedback."""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
import json,hashlib,sys
D=Path(__file__).resolve().parent;parent=D.parent
BASE=np.load(D/'front.npz');P,F,REG=BASE['P'],BASE['F'],BASE['region']
CFG=json.loads((D/'front-receipt.json').read_text())['parameters']
W=CubicSpline(np.asarray(CFG['width'])[:,0],np.asarray(CFG['width'])[:,1]**2,bc_type='natural')
CAM=json.loads((parent/'registered-cameras.json').read_text())['frames'];CAM['40']=json.loads((D/'hrnet-f040-camera.json').read_text())
LBL=['Louter','Linner','Lupper','Llower','Rinner','Router','Rupper','Rlower','nose','mouthL','mouthR','chin']
PAR=['eyeShiftAbsX','eyeShiftY','eyeWidthFraction','eyeHeightFraction','eyeTilt','eyeDepthH','eyeDepthSlope','noseY','noseDepthH','mouthWidthFraction','mouthY','mouthDepthH','chinY','chinDepthH']
# All physical fit ranges and prior units frozen before accessing prediction
# values. Local bounded changes and one deterministic solve per arm.
B=np.array([.018,.016,.12,.15,.09,.010,.08,.024,.020,.30,.018,.012,.018,.018])
PR=np.array([.009,.008,.06,.07,.045,.006,.04,.012,.010,.15,.009,.006,.009,.009])
UP=np.array([[.085,.342],[.145,.416],[.260,.424],[.313,.374]])
LO=np.array([[.313,.374],[.263,.283],[.151,.249],[.085,.342]])
base_u=np.abs(P[:,0])/np.sqrt(np.maximum(W(np.clip(P[:,1],.008,.998)),1e-8))
base_u[[0,-1]]=0
nose_id=int(np.argmin(np.linalg.norm(P[:,:2]-[0.,.239],axis=1)));assert abs(P[nose_id,0])<1e-7
chin_id=0
def bump(t):
 q=np.clip(t,0,1);return q*q*q*(10+q*(-15+6*q))
def rangeb(x,a,b,da,db):return bump((x-a)/da)*bump((b-x)/db)
def localized(x,y,cx,cy,wx,wy):
 r=1-((x-cx)/wx)**2-((y-cy)/wy)**2
 return bump(r)
def deform(p):
 Q=P.copy();x,y=P[:,:2].T
 # Eye region only inside actual original core. Smooth zero at all its outer
 # edges. Compact single low smooth support; no head-wide translation.
 eye=rangeb(base_u,.08,.88,.20,.18)*rangeb(y,.255,.43,.065,.065)
 Q[:,2]+=eye*(p[5]+p[6]*(abs(x)-.20))
 # Nasal and lip controls independent of lateral cheeks; chin changes
 # smoothly confined to lower face. Original topology and index unchanged.
 w=localized(x,y,0,.239,.105,.097);Q[:,1]+=p[7]*w;Q[:,2]+=p[8]*w
 w=localized(x,y,0,.154,.125,.070);Q[:,1]+=p[10]*w;Q[:,2]+=p[11]*w
 w=bump((.13-y)/.122);Q[:,1]+=p[12]*w;Q[:,2]+=p[13]*w
 return Q
def curves(p):
 def tr(a):
  a=a.copy();a[:,0]=.2+(a[:,0]-.2)*(1+p[2])+p[0];a[:,1]=.345+(a[:,1]-.345)*(1+p[3])+p[1]+p[4]*(a[:,0]-.2);return a
 return tr(UP),tr(LO)
def be(a,t):
 return np.array([(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3])@a
def sample(a,n=17):return np.array([be(a,t)for t in np.linspace(0,1,n)])
def eval_chart(Q,xy):
 T=Q[F];a=T[:,0,:2];b=T[:,1,:2]-a;c=T[:,2,:2]-a;det=b[:,0]*c[:,1]-b[:,1]*c[:,0]
 if np.any(det<=1e-12):raise ValueError('front fold in deform')
 v=np.asarray(xy)[None,:,:]-a[:,None,:];u=(v[:,:,0]*c[:,None,1]-v[:,:,1]*c[:,None,0])/det[:,None];w=(b[:,None,0]*v[:,:,1]-b[:,None,1]*v[:,:,0])/det[:,None];hit=(u>=-1e-8)&(w>=-1e-8)&(u+w<=1+1e-8)
 ans=[];idx=[]
 for j,xy0 in enumerate(xy):
  ids=np.flatnonzero(hit[:,j])
  if not len(ids):raise ValueError('semantic target escaped physical front chart')
  i=ids[0];a0=T[i,0,2];z=a0+u[i,j]*(T[i,1,2]-a0)+w[i,j]*(T[i,2,2]-a0);ans.append([*xy0,z]);idx.append(i)
 return np.asarray(ans),np.asarray(idx)
def landmarks(p):
 Q=deform(p);u,l=curves(p)
 # The topology labels are original real physical aperture junctions and
 # centre of its upper/lower margin. Screen-left world −X source convention.
 L=np.array([u[-1],u[0],be(u,.5),be(l,.5)])*[-1,1]
 R=np.array([u[0],u[-1],be(u,.5),be(l,.5)])
 mx=.019*(1+p[9]);my=.114+p[10]
 other=np.array([[-mx,my],[mx,my]])
 K,ix=eval_chart(Q,np.vstack([L,R,other]))
 K=np.vstack([K[:8],Q[nose_id],K[8:],Q[chin_id]])
 return K,Q
def project(K,o):
 a=np.deg2rad(o['yaw'])
 return np.c_[o['centerX']+264*(K[:,0]*np.cos(a)-K[:,2]*np.sin(a)),180-264*(K[:,1]-o['centerY'])]
def fit_one(name,obs):
 rows=[];weights=[]
 for f in ['0','40']:
  for j,key in enumerate(LBL):
   v=obs[f][j]
   if v is None:continue
   rows.append((f,j,np.asarray(v,float)))
   # Soft source nose/lip semantic ambiguity; exact same weights both arms.
   weights.append(.5 if key.startswith('mouth') or key=='nose' else 1.)
 def residual(p):
  try:
   K,Q=landmarks(p);q=np.array([project(K,CAM[f])[j]-v for f,j,v in rows]);q*=np.sqrt(weights)[:,None]
   u,l=curves(p);xy=np.vstack([sample(u),sample(l)])
   # Keep actual requested aperture within common fixed physical inner core.
   # Smooth conservative source-independent margin bounds, final true
   # triangle cut validates exact physical protected domain.
   ux=abs(xy[:,0])/np.sqrt(np.maximum(W(np.clip(xy[:,1],.008,.998)),1e-8))
   wall=np.r_[np.maximum(ux-.865,0),np.maximum(.261-xy[:,1],0),np.maximum(xy[:,1]-.423,0)]
   return np.r_[q.reshape(-1),2*p/PR,300*wall]
  except ValueError:
   return np.full(2*len(rows)+len(PAR)+3*34,1e4)+np.r_[np.zeros(2*len(rows)),2*p/PR,np.zeros(3*34)]
 sol=least_squares(residual,np.zeros(len(PAR)),bounds=(-B,B),loss='soft_l1',f_scale=3,max_nfev=60,ftol=1e-8,xtol=1e-8,gtol=1e-8)
 p=sol.x;K,Q=landmarks(p);u,l=curves(p)
 return p,{'status':int(sol.status),'nfev':int(sol.nfev),'cost':float(sol.cost),'params':dict(zip(PAR,p.tolist())),'actualP':Q,'upper':u,'lower':l}
def errors(q,obs):
 out={}
 for f,ls in obs.items():
  K,_=landmarks(q);pred=project(K,CAM[f]);err={}
  for j,v in enumerate(ls):
   if v is not None:err[LBL[j]]=float(np.linalg.norm(pred[j]-v))
  out[f]={'meanPx':float(np.mean(list(err.values()))),'perLabelPx':err,'observed':len(err)}
 return out
def main():
 # Input manually converted verified actual two independent train prediction
 # receipts to common registered coordinate roster, no synthesis of labels.
 input=json.loads((D/'hrnet-manual-train.json').read_text());assert input['labels']==LBL
 a,b=input['manual'],input['hrnet'];common={}
 for f in ['0','40']:
  mask=[va is not None and vb is not None for va,vb in zip(a[f],b[f])]
  a[f]=[va if m else None for va,m in zip(a[f],mask)];b[f]=[vb if m else None for vb,m in zip(b[f],mask)];common[f]=int(sum(mask))
 assert sum(common.values())>=14
 held=json.loads((D/'hrnet-held-manual.json').read_text())['frames']
 out={'scope':'Original visible front shell, same actual source manual vs HRNet observation fit; fixed camera and common labels, no 3D truth. Held source frames from same previously viewed clip. Mouth fixed pigment endpoints not animated cavity.','sourceInputSha256':hashlib.sha256((D/'hrnet-manual-train.json').read_bytes()).hexdigest(),'heldSha256':hashlib.sha256((D/'hrnet-held-manual.json').read_bytes()).hexdigest(),'bounds':dict(zip(PAR,B.tolist())),'priorUnits':dict(zip(PAR,PR.tolist())),'commonLabels':common,'arms':{}}
 for name,obs in [('base',None),('manual',a),('hrnet',b)]:
  if obs is None:
   p=np.zeros(len(PAR));K,Q=landmarks(p);u,l=curves(p);rr={'params':dict(zip(PAR,p.tolist())),'status':0,'nfev':0,'cost':None,'actualP':Q,'upper':u,'lower':l}
  else:p,rr=fit_one(name,obs)
  Q=rr.pop('actualP');u=rr.pop('upper');l=rr.pop('lower')
  rr['trainManual']=errors(p,a);rr['trainHRNet']=errors(p,b);rr['heldManual']=errors(p,held)
  rr['landmarkWorldH']=landmarks(p)[0].tolist()
  rr['changedCarrierPositions']=int(np.count_nonzero(np.linalg.norm(Q-P,axis=1)>1e-8));rr['maxCarrierShiftH']=float(np.linalg.norm(Q-P,axis=1).max())
  np.savez_compressed(D/f'fit-{name}.npz',P=Q.astype('float32').astype(float),F=F,region=REG,upperControls=u,lowerControls=l,params=p)
  out['arms'][name]=rr
 print(json.dumps({k:{x:float(np.mean([z['meanPx']for z in a[x].values()]))for x in ['trainManual','trainHRNet','heldManual']}for k,a in out['arms'].items()},indent=2))
 (D/'hrnet-fit-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
