"""Only observation JSON and stock sweep. B/C independent conventional interpolation/ellipse."""
import os
from pathlib import Path
import sys,subprocess,time,json,hashlib,collections
import numpy as np
from scipy.interpolate import make_interp_spline
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']).resolve(strict=True);sys.path.insert(0,str(R/'base/qa'))
from tiny_glb import write,SIZE
from strict_crossing_gate import exact,mesh
from posed_glb import PosedGLB
SIZE[2]='VEC2' # Standard glTF attribute for independently generated UV.
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unit_octants(rational=False):
 if not rational:
  t=np.arange(8)*np.pi/4
  return np.c_[np.cos(t),np.sin(t)]
 a=np.array([[1,0],[0,1],[-1,0],[0,-1]],float);v=[]
 for k in range(4):
  p=a[k];q=a[(k+1)%4];v.append(p)
  w=np.sqrt(.5);v.append((.25*p+.5*w*(p+q)+.25*q)/(.5+.5*w))
 return np.asarray(v)
def rings(S,rational):
 # S is actual estimated 16 stations of c(x,y,z), rx,rz; no source geometry.
 θ=unit_octants(rational)
 p=np.repeat(S[:,:3],8,axis=0).reshape(16,8,3)
 p[:,:,0]+=S[:,3,None]*θ[None,:,0]
 p[:,:,2]+=S[:,4,None]*θ[None,:,1]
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
 # Orient physical triangle mesh globally; no per-face repairs.
 if volume(P,T)<0:T=T[:,[0,2,1]]
 return P,T
def volume(P,T):
 Q=P[T];Q=Q-P.mean(0)
 return float(np.einsum('ij,ij->i',Q[:,0],np.cross(Q[:,1],Q[:,2])).sum()/6)
def normal(P,T):
 v=P[T];W=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,T[:,j],W)
 return N/np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-30)
def topology(P,T):
 ed=collections.Counter(tuple(sorted((int(a),int(b))))for t in T for a,b in zip(t,np.roll(t,-1)))
 di=collections.Counter((int(a),int(b))for t in T for a,b in zip(t,np.roll(t,-1)))
 q=P[T];a=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)*.5
 return {'V':len(P),'T':len(T),'Euler':len(P)-len(ed)+len(T),'boundary':sum(v==1 for v in ed.values()),'nonmanifold':sum(v>2 for v in ed.values()),'sameDirected':sum(v>1 for v in di.values()),'degenerate':int(np.sum(a<1e-12)),'signedVolumeM3':volume(P,T),'strictSelf':len(exact(P.astype(float),T,np.ones(len(T),bool)))}
def uvpack(P,T):
 # Physical P exact, duplicate only angular seam + two independent planar cap charts.
 N=normal(P,T);new=[];ns=[];uv=[];ix=[];lookup={};mapidx=[]
 def add(v,key,x):
  k=(int(v),key)
  if k not in lookup:lookup[k]=len(new);new.append(P[v]);ns.append(N[v]);uv.append(x);mapidx.append(v)
  return lookup[k]
 for f in T:
  ids=[]
  if np.any(f>=128):
   cap=0 if 128 in f else 1
   for v in f:
    if v>=128:z=(0.,0.)
    else:
     t=(v%8)*np.pi/4;z=(np.cos(t),np.sin(t))
    uv0=(.90+z[0]*.045,(.20 if cap==0 else .80)+z[1]*.045)
    ids.append(add(v,'cap'+str(cap),uv0))
  else:
   seam=0 in (f%8) and 7 in (f%8)
   for v in f:
    a=int(v%8);b=int(v//8);u=8 if seam and a==0 else a
    ids.append(add(v,'seam'if u==8 else 'side',(.80*u/8,b/15)))
  ix.append(ids)
 q=np.array(new);t=np.array(ix);u=np.array(uv);mi=np.array(mapidx);assert np.array_equal(mi[t],T)and np.array_equal(q,P[mi])
 area=(u[t[:,1],0]-u[t[:,0],0])*(u[t[:,2],1]-u[t[:,0],1])-(u[t[:,1],1]-u[t[:,0],1])*(u[t[:,2],0]-u[t[:,0],0])
 assert np.all(np.abs(area)>1e-10) and u.min()>=0 and u.max()<=1
 return q,t,np.array(ns),u,mi,{'rawExportV':len(q),'rawT':len(t),'actualWeldedV':len(P),'UVminAbsDoubleArea':float(np.abs(area).min()),'UVZeroAreaTriangles':int((np.abs(area)<=1e-10).sum()),'atlasBands':'side U0–0.8, cap charts U0.855–0.945, distinct V bands'}
if __name__=='__main__':
 st=time.monotonic();out=D/'private-candidates';out.mkdir(exist_ok=True,mode=0o700);obs=json.loads((D/'observations/observed-controls.json').read_text())
 r=subprocess.run(['node',str(D/'sweep.mjs')],capture_output=True,text=True,check=True);stock=json.loads((out/'stock-sweep.json').read_text());sd={q['name']:q for q in stock}
 results={}
 for q in obs['locks']:
  name=q['name'];rec={};results[name]=rec
  if not q['eligible']:continue
  A=sd[name];S=np.asarray(q['stations'],float);S[:,3:]=np.maximum(S[:,3:],.00025);tt=(S[:,1]-S[0,1])/(S[-1,1]-S[0,1]);assert np.all(np.diff(tt)>0);T0=np.linspace(0,1,16)
  for k in ['A','B','C']:
   t=time.monotonic()
   if k=='A':
    if not A['valid']:rec[k]={'valid':False,'reason':A['reason'],'seconds':A['seconds']};continue
    P,I=np.asarray(A['vertices']),np.asarray(A['indices']).reshape(-1,3);estimated=np.asarray([x['center'] for x in A['sections']]);fitinfo={'majorAxis':A['axis'],'globalDepthM':A['depth'],'guideApproxArcStations':len(estimated),'geometrySecondsStock':A['seconds']}
   else:
    if k=='B':
     Q=np.column_stack([np.interp(T0,tt,S[:,j])for j in range(5)]);fitinfo={'longitudinalFamily':'piecewise linear','observedControls':11}
    else:
     spline=make_interp_spline(tt,S,k=3,axis=0);Q=spline(T0);check=spline(np.linspace(0,1,400))
     fitinfo={'longitudinalFamily':'degree3 clamped interpolating B-spline, rational quadratic ellipse','observedControls':11,'numberSplineCoefficients':len(spline.c),'interpolatedControlMaxAbsM':float(np.max(abs(spline(tt)-S))),'denseMinRxRzM':float(np.min(check[:,3:]))}
     if not np.isfinite(check).all()or np.min(check[:,3:])<=0:rec[k]={'valid':False,'reason':'nonpositive/nonfinite cubic continuous radius','fitInfo':fitinfo};continue
    P,I=rings(Q,k=='C')
   # Evaluate eventual Float32 standard mesh, including exact native export/index/UV readback.
   P=P.astype('f4').astype(float);assert len(P)==130 and len(I)==256 and np.isfinite(P).all();geom=topology(P,I);fitSec=time.monotonic()-t;t=time.monotonic()
   p,i,n,uv,m,uvrec=uvpack(P,I);fn=out/f'{name}-{k}.glb';write(fn,[{'name':name,'mesh':0}],[{'name':name,'primitives':[{'attributes':{'POSITION':p,'NORMAL':n,'TEXCOORD_0':uv},'indices':i.ravel(),'material':0}]}],materials=[{'name':'clay geometry diagnostic','doubleSided':False,'pbrMetallicRoughness':{'baseColorFactor':[.8,.77,.72,1],'roughnessFactor':.8}}])
   _,v,ix,_=mesh(fn,name,0);assert np.array_equal(v,p) and np.array_equal(ix,i)
   glb=PosedGLB(fn);pr=next(x[3]for x in glb.surfaces());u=glb.array(pr['attributes']['TEXCOORD_0']);assert np.array_equal(u,uv.astype('f4'))
   assert np.array_equal(v[ix],P[I]) # exact geometric triangle coordinates after UV seam duplication
   np.savez(out/f'{name}-{k}.npz',P=P,I=I)
   rec[k]={'valid':True,'geometry':geom,'fitInfo':fitinfo,'newUVDiagnostic':uvrec,'secondsParameterFitAndGeometry':(A['seconds'] if k=='A' else 0)+fitSec,'secondsExportReload':time.monotonic()-t,'standardGLBSha':sha(fn),'candidatePhysicalSHA':sha(out/f'{name}-{k}.npz'),'exactStandardP_I_UVReadback':True}
   print(name,k,rec[k],flush=True)
 rr={'observationsSHA':sha(D/'observations/observed-controls.json'),'fitSeconds':time.monotonic()-st,'arms':results}
 (D/'fit-receipt.json').write_text(json.dumps(rr,indent=2)+'\n')
 (D/'candidate-freeze.json').write_text(json.dumps({'prefitSHA':sha(D/'prefit.sha256'),'protocolSHA':sha(D/'protocol.md'),'observationSHA':rr['observationsSHA'],'fitReceiptSHA':sha(D/'fit-receipt.json'),'candidates':{str(fn.relative_to(D)):sha(fn)for fn in sorted(out.glob('*'))if fn.suffix in ('.npz','.glb')},'scope':'All candidates frozen before held/source interior evaluation.'},indent=2)+'\n')
