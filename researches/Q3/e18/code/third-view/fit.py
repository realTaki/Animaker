"""D: only original measured 2D controls plus new measured 45-degree widths."""
import os
from pathlib import Path
import json,hashlib,time,ast,sys,collections
import numpy as np
D=Path(__file__).parent;W=D.parent;R=Path(os.environ['ANIMAKE_REPO']).resolve(strict=True);sys.path.insert(0,str(R/'base/qa'))
from tiny_glb import write,SIZE
from strict_crossing_gate import exact,mesh
from posed_glb import PosedGLB
SIZE[2]='VEC2'
s=ast.parse((W/'fit.py').read_text());need={'sha','unit_octants','volume','normal','topology','uvpack'}
exec(compile(ast.Module(body=[x for x in s.body if isinstance(x,ast.FunctionDef)and x.name in need],type_ignores=[]),'shared_exact_stock_uv','exec'))
def rings_rho(S,rho):
 theta=unit_octants(False);a,b=theta[:,0],theta[:,1]
 p=np.repeat(S[:,:3],8,axis=0).reshape(16,8,3)
 p[:,:,0]+=S[:,3,None]*a[None]
 p[:,:,2]+=S[:,4,None]*(rho[:,None]*a[None]+np.sqrt(1-rho*rho)[:,None]*b[None])
 P=np.vstack([p.reshape(-1,3),S[0,:3],S[-1,:3]])
 T=[]
 for i in range(15):
  for j in range(8):
   a=i*8+j;b=i*8+(j+1)%8;c=a+8;d=b+8;T.extend([[a,b,c],[b,d,c]])
 for i in (0,15):
  k=128+int(i==15)
  for j in range(8):
   a=i*8+j;b=i*8+(j+1)%8;T.append([k,b,a]if i==0 else [k,a,b])
 T=np.asarray(T,int)
 if volume(P,T)<0:T=T[:,[0,2,1]]
 return P,T
if __name__=='__main__':
 st=time.monotonic();obs=json.loads((W/'observations/observed-controls.json').read_text());o3=json.loads((D/'new-observations.json').read_text())
 assert o3['originalObservedControlsSHA']==sha(W/'observations/observed-controls.json')
 out=D/'private-candidates';out.mkdir(mode=0o700,exist_ok=True);recs={}
 for q in obs['locks']:
  name=q['name'];r=next(x for x in o3['locks']if x['name']==name)
  if not r['eligible']:recs[name]={'eligible':False};continue
  s0=time.monotonic();S=np.asarray(q['stations'],float);S[:,3:]=np.maximum(S[:,3:],.00025)
  assert [x['row'] for x in r['rowObservations']]==[x['row']for x in q['rowPairs']]
  wx,wz=S[:,3],S[:,4];w45=np.asarray([p['halfWidthM']for p in r['rowObservations']]);raw=(.5*(wx*wx+wz*wz)-w45*w45)/(wx*wz);rho=np.clip(raw,-.95,.95)
  fitw=np.sqrt(.5*(wx*wx+wz*wz)-rho*wx*wz);res=abs(fitw-w45)*1000
  tt=(S[:,1]-S[0,1])/(S[-1,1]-S[0,1]);T0=np.linspace(0,1,16);Q=np.column_stack([np.interp(T0,tt,S[:,j])for j in range(5)]);Rho=np.interp(T0,tt,rho)
  checkt=np.linspace(0,1,400);Wx=np.interp(checkt,tt,wx);Wz=np.interp(checkt,tt,wz);Rho0=np.interp(checkt,tt,rho)
  cov=np.asarray([[Wx*Wx,Wx*Wz*Rho0],[Wx*Wz*Rho0,Wz*Wz]]).transpose(2,0,1);mineig=float(np.linalg.eigvalsh(cov).min());mindet=float(np.min(np.linalg.det(cov)))
  assert mineig>0 and mindet>0
  P,I=rings_rho(Q,Rho);P=P.astype('f4').astype(float);geom=topology(P,I);tFit=time.monotonic()-s0
  assert len(P)==130 and len(I)==256 and np.isfinite(P).all()
  s0=time.monotonic();p,i,n,uv,m,uvrec=uvpack(P,I);fn=out/f'{name}-D.glb';write(fn,[{'name':name,'mesh':0}],[{'name':name,'primitives':[{'attributes':{'POSITION':p,'NORMAL':n,'TEXCOORD_0':uv},'indices':i.ravel(),'material':0}]}],materials=[{'name':'clay geometry diagnostic','doubleSided':False,'pbrMetallicRoughness':{'baseColorFactor':[.8,.77,.72,1],'roughnessFactor':.8}}])
  _,v,ix,_=mesh(fn,name,0);glb=PosedGLB(fn);u=glb.array(next(z[3]for z in glb.surfaces())['attributes']['TEXCOORD_0']);assert np.array_equal(v,p)and np.array_equal(ix,i)and np.array_equal(u,uv.astype('f4'))and np.array_equal(v[ix],P[I])
  np.savez(out/f'{name}-D.npz',P=P,I=I)
  recs[name]={'eligible':True,'valid':True,'geometry':geom,'newUVDiagnostic':uvrec,'secondsParameterFitAndGeometry':tFit,'secondsExportReload':time.monotonic()-s0,'rhoRaw':raw.tolist(),'rhoClipped':rho.tolist(),'clippedCount':int(np.sum(raw!=rho)),'widthResidualAfterSPDClipMm':res.tolist(),'meanNewWidthResidualMm':float(np.mean(res)),'meanAbsNewMidpointMismatchPx':float(np.mean([abs(x['midpointMismatchPx'])for x in r['rowObservations']])),'minDenseCovEigenvalueM2':mineig,'minDenseCovDetM4':mindet,'fixedOriginalCentersAndWidths':True,'standardGLBSha':sha(fn),'candidatePhysicalSHA':sha(out/f'{name}-D.npz'),'exactStandardP_I_UVReadback':True}
  print(name,recs[name],flush=True)
 rr={'fitSeconds':time.monotonic()-st,'originalObservedControlsSHA':o3['originalObservedControlsSHA'],'newObservationsSHA':sha(D/'new-observations.json'),'arms':recs};(D/'fit-receipt.json').write_text(json.dumps(rr,indent=2)+'\n')
 (D/'candidate-freeze.json').write_text(json.dumps({'prefitSHA':sha(D/'prefit.sha256'),'priorOriginalFreezeSHA':sha(W/'candidate-freeze.json'),'priorOriginalSealSHA':sha(W/'final-private-seal.sha256'),'fitReceiptSHA':sha(D/'fit-receipt.json'),'newObservationSHA':rr['newObservationsSHA'],'candidates':{str(p.relative_to(D)):sha(p)for p in sorted(out.glob('*'))}},indent=2)+'\n')
