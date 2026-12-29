"""Independent mathematical profiles on exact guide controls; fitter reads only observed controls."""
import os
from pathlib import Path
import ast,sys,json,hashlib,time,collections
import numpy as np
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']).resolve(strict=True);parent=Path(os.environ['ANIMAKE_E18_WORK']).resolve(strict=True);sys.path.insert(0,str(R/'base/qa'))
from tiny_glb import write,SIZE
from strict_crossing_gate import exact,mesh
from posed_glb import PosedGLB
SIZE[2]='VEC2'
s=ast.parse((parent/'fit.py').read_text());need={'sha','unit_octants','volume','normal','topology','uvpack','rings'}
exec(compile(ast.Module(body=[x for x in s.body if isinstance(x,ast.FunctionDef)and x.name in need],type_ignores=[]),'same_e18_B_helpers','exec'))
LENS=np.array([[1,-1],[.6,.5],[0,1],[-.6,.5],[-1,-1],[-.6,-1],[0,-1],[.6,-1]],float)
def section_ring(Q,kind,axis=0,sign=1):
 if kind=='ellipse':return rings(Q,False)
 xy=LENS
 P=np.repeat(Q[:,:3],8,axis=0).reshape(16,8,3)
 minor=2 if axis==0 else 0
 P[:,:,axis]+=Q[:,3 if axis==0 else 4,None]*xy[None,:,0]
 P[:,:,minor]+=sign*Q[:,4 if axis==0 else 3,None]*xy[None,:,1]
 P=np.vstack([P.reshape(-1,3),Q[0,:3],Q[-1,:3]])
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
def sparse(t,r,m,a,p=.00025):
 if a==1:raise ValueError('maximum at tip contradicts fixed pointed-tip prior')
 if a==0:return p+(m-p)*np.sin(.5*np.pi*(1-t))
 out=np.empty_like(t,dtype=float);left=t<=a
 out[left]=r+(m-r)*np.sin(.5*np.pi*t[left]/a);out[~left]=p+(m-p)*np.sin(.5*np.pi*(1-t[~left])/(1-a))
 return out
if __name__=='__main__':
 st=time.monotonic();out=D/'private-candidates';out.mkdir(exist_ok=True,mode=0o700);obs=json.loads((D/'observations/observed-controls.json').read_text());results={}
 for q in obs['locks']:
  name=q['name'];rec={};results[name]=rec
  if not q['eligible']:continue
  S=np.asarray(q['stations'],float);S[:,3:]=np.maximum(S[:,3:],.00025);t=(S[:,1]-S[0,1])/(S[-1,1]-S[0,1]);assert np.all(np.diff(t)>0);tt=np.linspace(0,1,16);base=np.column_stack([np.interp(tt,t,S[:,j])for j in range(5)]);axis=0 if np.median(S[:,3])>=np.median(S[:,4]) else 2;minor=2 if axis==0 else 0;sign=1 if np.median(S[:,minor])>=0 else -1
  sourceCenters=base[:,:3].copy()
  for k in ['A','B','C']:
   t0=time.monotonic();Q=base.copy();dsc=[]
   if k=='C':
    for j in (3,4):
     a=int(np.argmax(S[:,j]));m=float(S[a,j]);r=float(S[0,j]);at=float(t[a])
     if at==1:break
     w=sparse(tt,r,m,at);Q[:,j]=w
     # Continuum function exact retained controls and shape endpoints.
     assert np.allclose(sparse(np.array([0.,at,1.]),r,m,at),[r,m,.00025],atol=1e-12)
     dsc.append({'dimension':'x'if j==3 else 'z','observedMaxHalfwidthM':m,'observedMaxPosition':at,'observedRootHalfwidthM':r,'tipFloorM':.00025,'wideRootMonotone':at==0.,'retainedScalarDescriptors':3})
    if len(dsc)!=2:rec[k]={'valid':False,'reason':'observed maximum at tip, conflicts with fixed pointed profile'};continue
   P,I=section_ring(Q,'lens'if k=='B'else 'ellipse',axis,sign);P=P.astype('f4').astype(float)
   assert np.array_equal(Q[:,:3],sourceCenters)and len(P)==130 and len(I)==256 and np.isfinite(P).all()
   assert np.array_equal(P[-2:],sourceCenters[[0,-1]].astype('f4').astype(float))
   # Actual physical projected section support at every sampled station, not only analytic.
   ringsp=P[:128].reshape(16,8,3);lo=ringsp.min(1);hi=ringsp.max(1)
   wantlo=Q[:,:3].copy();wanthi=wantlo.copy();wantlo[:,[0,2]]-=Q[:,3:];wanthi[:,[0,2]]+=Q[:,3:]
   supporterr=float(max(np.max(abs(lo-wantlo)),np.max(abs(hi-wanthi))))
   assert supporterr<2e-7
   # Repeat actual parameter construction with same source input exact, no generated perturbation target.
   P0,I0=section_ring(Q,'lens'if k=='B'else 'ellipse',axis,sign);assert np.array_equal(P0.astype('f4').astype(float),P)and np.array_equal(I,I0)
   geom=topology(P,I);tFit=time.monotonic()-t0;t0=time.monotonic()
   p,i,n,uv,m,uvrec=uvpack(P,I);fn=out/f'{name}-{k}.glb';write(fn,[{'name':name,'mesh':0}],[{'name':name,'primitives':[{'attributes':{'POSITION':p,'NORMAL':n,'TEXCOORD_0':uv},'indices':i.ravel(),'material':0}]}],materials=[{'name':'geometry diagnostic','doubleSided':False,'pbrMetallicRoughness':{'baseColorFactor':[.8,.77,.72,1],'roughnessFactor':.8}}])
   _,v,ix,_=mesh(fn,name,0);glb=PosedGLB(fn);u=glb.array(next(z[3]for z in glb.surfaces())['attributes']['TEXCOORD_0']);assert np.array_equal(v,p)and np.array_equal(ix,i)and np.array_equal(u,uv.astype('f4'))and np.array_equal(v[ix],P[I])
   np.savez(out/f'{name}-{k}.npz',P=P,I=I)
   rec[k]={'valid':True,'geometry':geom,'family':'flat-back asymmetric pointed lens'if k=='B'else 'axis ellipse','widthInput':'sparse max/position/root plus fixed taper'if k=='C'else 'all 11 observed pairs','shapePrior':{'widthAxis':'x'if axis==0 else'z','outwardMinorSign':sign,'normalizedSection':LENS.tolist()}if k=='B'else None,'sparseWidthDescriptors':dsc,'retainedWidthScalarDescriptors':6 if k=='C'else 22,'actualCenterAndCapExact':True,'actualProjectedSupportMaxErrorM':supporterr,'sameInputDeterministicGeometry':True,'newUVDiagnostic':uvrec,'secondsParameterFitAndGeometry':tFit,'secondsExportReload':time.monotonic()-t0,'standardGLBSha':sha(fn),'candidatePhysicalSHA':sha(out/f'{name}-{k}.npz'),'exactStandardP_I_UVReadback':True}
   print(name,k,rec[k],flush=True)
 rr={'observationsSHA':sha(D/'observations/observed-controls.json'),'elapsedFitSeconds':time.monotonic()-st,'arms':results}
 (D/'fit-receipt.json').write_text(json.dumps(rr,indent=2)+'\n')
 (D/'candidate-freeze.json').write_text(json.dumps({'prefitSHA':sha(D/'prefit.sha256'),'protocolSHA':sha(D/'protocol.md'),'observationSHA':rr['observationsSHA'],'fitReceiptSHA':sha(D/'fit-receipt.json'),'candidates':{str(fn.relative_to(D)):sha(fn)for fn in sorted(out.glob('*'))if fn.suffix in ('.npz','.glb')},'scope':'All actual candidates frozen before native true geometry and held evaluation.'},indent=2)+'\n')
