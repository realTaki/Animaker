"""Nested ellipse/camber row fit. Reads only observed row support/visible ray samples."""
import os
from pathlib import Path
import sys,json,time,hashlib,ast,collections
import numpy as np
from scipy.optimize import minimize
from scipy.interpolate import PchipInterpolator
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']);sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster
from strict_crossing_gate import exact,mesh
from tiny_glb import write,SIZE
from posed_glb import PosedGLB
SIZE[2]='VEC2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
z=ast.parse(Path(os.environ['ANIMAKE_E18_FIT']).read_text());exec(compile(ast.Module(body=[a for a in z.body if isinstance(a,ast.FunctionDef)and a.name in {'volume','normal','topology','uvpack'}],type_ignores=[]),'previous_geometry_helpers','exec'))
thetaSample=np.arange(8)*np.pi/4;S=np.cos(thetaSample);W=np.sin(thetaSample)
def polygon(p,sign):
 cx,cz,theta,a,b,h=p;u=np.array([np.cos(theta),np.sin(theta)]);v=sign*np.array([-u[1],u[0]])
 return np.array([cx,cz])[None]+a*S[:,None]*u[None]+(h*(1-S*S)+b*W)[:,None]*v[None]
def ray_envelope(P,right,back,u):
 x=P@right;n=P@back;x0=x[:,None];x1=np.roll(x,-1)[:,None];n0=n[:,None];n1=np.roll(n,-1)[:,None];dx=x1-x0
 frac=np.divide(u[None]-x0,dx,out=np.zeros((8,len(u))),where=np.abs(dx)>1e-12)
 ok=(np.abs(dx)>1e-12)&(frac>=-1e-10)&(frac<=1+1e-10)
 values=np.where(ok,n0+frac*(n1-n0),-np.inf)
 # Parallel exact ray-at-vertex, if any, include nearer endpoint.
 on=(np.abs(dx)<=1e-12)&(abs(u[None]-x0)<=1e-10)
 values=np.maximum(values,np.where(on,np.maximum(n0,n1),-np.inf))
 v=values.max(0);miss=~np.isfinite(v);nearest=np.argmin(abs(x[:,None]-u[None]),axis=0);v[miss]=n[nearest[miss]]
 dist=np.where(miss,np.abs(x[nearest]-u),0.)
 return v,dist,miss
def supports(P,right):
 a=P[:,0];b=P[:,1];c=P@right
 return np.array([a.min(),a.max(),b.min(),b.max(),c.min(),c.max()])
def decode(q,C,W,theta):
 x=np.array([q[0]*W+C[0],q[1]*W+C[1],theta+q[2],q[3]*W,q[4]*W,0.])
 if len(q)==6:x[5]=q[5]*W
 return x
def fitrow(row,theta,arm,right,back):
 st=time.monotonic();sup=np.array(row['orthoSupportXZMm']+row['thirdSupportUMm']);W=float(max(sup[1::2]-sup[::2]));C=np.array(row['observedXZBboxCenterMm']);val=np.array(row['thirdVisibleSamplesU_NMm']);u,n=val.T;sg=row['vSignTowardCamera'];floor=.25/W
 lo=np.array([-.5,-.5,-np.pi/4,floor,floor]+([-0.75]if arm=='B'else[]));hi=np.array([.5,.5,np.pi/4,.9,.9]+([.75]if arm=='B'else[]))
 x0=np.array([0.,0.,0.,max(.25,row['observedChordLengthMm']/2)/W,max(.25,.25*min(sup[1]-sup[0],sup[3]-sup[2]))/W]+([0.]if arm=='B'else[]));x0=np.clip(x0,lo,hi)
 calls=0
 def terms(q):
  p=decode(q,C,W,theta);P=polygon(p,sg);sn=supports(P,right);pred,dist,miss=ray_envelope(P,right,back,u)
  reg=.005*(np.mean((q[:5]-x0[:5])**2)+(q[5]**2 if len(q)==6 else 0.))
  t0=float(np.mean(((sn-sup)/2)**2));t1=float(np.mean(((pred-n)/2)**2));t2=float(4*np.mean((dist/2)**2))
  return {'support':t0,'visibleDepth':t1,'uncovered':t2,'reg':float(reg)},int(miss.sum()),float(np.mean(abs(sn-sup))),float(np.mean(abs(pred-n)))
 def fun(q):
  nonlocal calls
  calls+=1;return float(sum(terms(q)[0].values()))
 init=terms(x0)
 r=minimize(fun,x0,method='Powell',bounds=list(zip(lo,hi)),options={'xtol':1e-5,'ftol':1e-7,'maxiter':100,'maxfev':1800})
 assert calls==r.nfev<=1800
 p=decode(r.x,C,W,theta);terms1,miss,sm,dm=terms(r.x);valid=bool(r.success and np.isfinite(p).all()and np.isfinite(r.fun)and np.all(r.x>=lo-1e-9)and np.all(r.x<=hi+1e-9))
 return p,{'row':row['row'],'initialNormalized':x0.tolist(),'initialObjective':sum(init[0].values()),'initialTerms':init[0],'initialMissedRays':init[1],'actualNormalized':r.x.tolist(),'coefficientsMmRadians':p.tolist(),'actualObjective':float(r.fun),'actualTerms':terms1,'missedRays':miss,'supportMeanAbsMm':sm,'visibleNearMeanAbsMm':dm,'success':bool(r.success),'valid':valid,'status':int(r.status),'message':str(r.message),'actualObjectiveCalls':calls,'iterations':int(r.nit),'elapsedSeconds':time.monotonic()-st,'bounds':np.c_[lo,hi].tolist()}
def ring_mesh(P):
 f=[]
 for k in range(15):
  for j in range(8):
   a=k*8+j;b=k*8+(j+1)%8;c=a+8;d=b+8;f.extend([[a,b,c],[b,d,c]])
 for k in (0,15):
  i=128+int(k==15)
  for j in range(8):
   a=k*8+j;b=k*8+(j+1)%8;f.append([i,b,a]if k==0 else[i,a,b])
 f=np.asarray(f,int)
 return f[:,[0,2,1]]if volume(P,f)<0 else f
def physical(q,y,sign):
 p=[]
 for row,yy in zip(q,y):
  v=polygon(row,sign);p.extend(np.c_[v[:,0],np.full(8,yy),v[:,1]])
 p=np.asarray([*p,[q[0,0],y[0],q[0,1]],[q[-1,0],y[-1],q[-1,1]]],float)*.001
 p=p.astype('f4').astype(float);I=ring_mesh(p);assert len(p)==130 and len(I)==256
 return p,I
def post_training(P,I,obs):
 cams=[Camera(c['target_m'],c['picture_height_m'],c['yaw_deg'],c['pitch_deg'],tuple(reversed(c['pixels'])))for c in obs['sourceCameras']]
 E=[];H=[];N=[]
 for c in cams:
  h,_,d=raster(c(P),I,c.size,one_sided=False);H.append(h);N.append(d)
 m=cams[0].span*1000/512
 for row in obs['observedRows']:
  r=row['row'];pred=[];ok=True;entry={'row':r}
  count=3 if 'thirdSupportUMm'in row else 2
  for j,c in enumerate(cams[:count]):
   x=np.flatnonzero(H[j][r]>=0)
   if not len(x):ok=False;break
   ep=(np.array([x[0],x[-1]+1])-256)*m+np.dot(c.axes[0],c.target)*1000
   pred.extend(ep if j!=1 else [-ep[1],-ep[0]])
  actual=np.array(row['orthoSupportXZMm']+(row['thirdSupportUMm']if count==3 else[]))
  entry['physicalSupportMAEMm']=float(np.mean(abs(np.asarray(pred)-actual)))if ok else None
  if count==3:
   x=np.asarray(row['thirdSampleColumns']);near=N[2][r,x]*1000+np.dot(cams[2].axes[2],cams[2].target)*1000;source=np.array(row['thirdVisibleSamplesU_NMm'])[:,1];common=np.isfinite(near);entry['physicalVisibleDepthMAEMm']=float(abs(near[common]-source[common]).mean())if common.any()else None;entry['commonObservedSamples']=int(common.sum())
  E.append(entry)
 return E
def main():
 st=time.monotonic();obs=json.loads((D/'observations/observed-rows.json').read_text());assert obs['qualified'];rows=obs['observedRows'];C=obs['sourceCameras'][2];right=np.asarray(C['axes_right_up_back'])[0,[0,2]];back=np.asarray(C['axes_right_up_back'])[2,[0,2]]
 theta=np.unwrap([r['observedInitialThetaRad']for r in rows[1:-1]]);signs=[r['vSignTowardCamera']for r in rows[1:-1]];assert len(set(signs))==1;sign=signs[0]
 fits={};qfit={};t=np.array([r['normalizedT']for r in rows]);y=np.array([r['yMm']for r in rows])
 for arm in ('A','B'):
  t0=time.monotonic();f=[];q=[]
  for n,row in enumerate(rows[1:-1]):
   p,r=fitrow(row,theta[n],arm,right,back);f.append(r);q.append(p)
   print(arm,row['row'],'valid',r['valid'],'calls',r['actualObjectiveCalls'],'objective',round(r['actualObjective'],5),'near mm',round(r['visibleNearMeanAbsMm'],4),'h',round(p[-1],3),flush=True)
  qfit[arm]=q;fits[arm]={'rows':f,'allInteriorRowsValid':all(r['valid']for r in f),'objectiveCallsTotal':sum(r['actualObjectiveCalls']for r in f),'elapsedSolveSeconds':time.monotonic()-t0}
  save(D/f'{arm}-row-fit-receipt.json',fits[arm])
 both=all(x['allInteriorRowsValid']for x in fits.values());record={'scope':'source-observed rows only','observedRowsSHA':sha(D/'observations/observed-rows.json'),'solver':'scipy Powell, bounded maxiter100,maxfev1800,xtol1e-5,ftol1e-7','arms':fits,'bothRowsValid':both,'elapsedFitSeconds':time.monotonic()-st}
 if not both:
  save(D/'fit-receipt.json',record);save(D/'candidate-freeze.json',{'beforeHeldTrueGeometry':True,'bothValid':False,'fitReceiptSHA':sha(D/'fit-receipt.json'),'reason':'one or more row solver/qualification failures; no candidate or held evaluation'})
  print('row solver failure; no candidate or held',flush=True);return
 # common fixed endpoint ring, circle based on observed support radius.
 endpoints=[]
 for row,ang in ((rows[0],theta[0]),(rows[-1],theta[-1])):
  sup=row['orthoSupportXZMm'];r=max(.25,min(sup[1]-sup[0],sup[3]-sup[2])/2);c0=row['observedXZBboxCenterMm'];endpoints.append([*c0,ang,r,r,0.])
 tt=np.linspace(0,1,16);yy=np.linspace(y[0],y[-1],16);O=D/'private-candidates';CAND={};allGeom=True
 for arm in ('A','B'):
  q=np.vstack([endpoints[0],qfit[arm],endpoints[1]]);q16=PchipInterpolator(t,q,axis=0)(tt);assert np.isfinite(q16).all()and (q16[:,3:5]>0).all()
  P,I=physical(q16,yy,sign);geom=topology(P,I)
  gate=bool(geom['Euler']==2 and geom['boundary']==geom['nonmanifold']==geom['sameDirected']==geom['degenerate']==geom['strictSelf']==0 and geom['signedVolumeM3']>0);allGeom=allGeom and gate
  CAND[arm]=(P,I,q16,q);fits[arm]['geometry']=geom;fits[arm]['actualGeometryGate']=gate
  print(arm,'geometry',geom,flush=True)
 assert np.array_equal(CAND['A'][1],CAND['B'][1])
 assert np.array_equal(CAND['A'][0][np.r_[0:8,120:130]],CAND['B'][0][np.r_[0:8,120:130]])
 if not allGeom:
  save(D/'fit-receipt.json',record);save(D/'candidate-freeze.json',{'beforeHeldTrueGeometry':True,'bothValid':False,'fitReceiptSHA':sha(D/'fit-receipt.json'),'reason':'actual physical mesh invalid; stop before held'})
  print('physical gate fail; no official held',flush=True);return
 O.mkdir(mode=0o700);tExport=time.monotonic()
 for arm,(P,I,q16,q)in CAND.items():
  np.savez(O/f'{arm}.npz',P=P,I=I,parameters=q16,trainParameters=q)
  p,i,n,uv,mi,uvrec=uvpack(P,I);fn=O/f'{arm}.glb';write(fn,[{'name':'hair-18','mesh':0}],[{'name':'hair-18','primitives':[{'attributes':{'POSITION':p,'NORMAL':n,'TEXCOORD_0':uv},'indices':i.ravel(),'material':0}]}],materials=[{'name':'section geometry diagnostic','doubleSided':False,'pbrMetallicRoughness':{'baseColorFactor':[.8,.77,.72,1]}}])
  _,v,ix,_=mesh(fn,'hair-18',0);glb=PosedGLB(fn);assert np.array_equal(v,p)and np.array_equal(ix,i)and np.array_equal(v[ix],P[I])and np.array_equal(glb.array(glb.doc['meshes'][0]['primitives'][0]['attributes']['TEXCOORD_0']),uv.astype('f4'))
  fits[arm].update({'standardGLBSHA':sha(fn),'physicalNPZSHA':sha(O/f'{arm}.npz'),'exactStandardPhysicalP_I_UVReadback':True,'generatedUV':uvrec,'actualPhysicalTrainingRows':post_training(P,I,obs),'commonEndpointsExact':True,'trainParametersMmRadians':q.tolist(),'generatedStationParametersMmRadians':q16.tolist()})
 record['actualExportAndTrainingDiagnosticSeconds']=time.monotonic()-tExport;record['totalStageSeconds']=time.monotonic()-st;save(D/'fit-receipt.json',record)
 save(D/'candidate-freeze.json',{'beforeHeldTrueGeometry':True,'bothValid':True,'fitReceiptSHA':sha(D/'fit-receipt.json'),'prefitSHA':sha(D/'prefit.sha256'),'protocolSHA':sha(D/'protocol.md'),'candidates':{p.name:sha(p)for p in sorted(O.iterdir())}})
 print('candidate freeze successful',record['totalStageSeconds'],flush=True)
if __name__=='__main__':main()
