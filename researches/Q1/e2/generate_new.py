"""Q1/e2: new risk/coverage experiment. Source-only generator, pure NumPy
actual indexed surface/pixel projection/depth; no access to earlier fixture
or any role/external mesh. All seeds/conditions in preregister.json."""
from pathlib import Path
import json,struct,hashlib
import numpy as np
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;PR=json.load(open(D/'preregister.json'));SIZE=480;origin=np.array([240.,240.])
def basis(a):
 a=np.radians(a);return np.array([[np.cos(a),0,-np.sin(a)],[0,1.,0],[np.sin(a),0,np.cos(a)]])
def cross2(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
def project(p,a):return p@basis(a).T+[240.,240.,0.]
def glb(P,F,path):
 p=(P*[.001,-.001,.001]).astype('<f4');f=F[:,[0,2,1]].astype('<u4');tri=p[f];m=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);nn=np.zeros_like(p)
 for k in range(3):np.add.at(nn,f[:,k],m)
 nn/=np.maximum(np.linalg.norm(nn,axis=1)[:,None],1e-9);arr=[p,nn,f.ravel()];buf=b'';vs=[];acs=[]
 for k,a in enumerate(arr):
  vs.append(dict(buffer=0,byteOffset=len(buf),byteLength=a.nbytes));buf+=a.tobytes();ac=dict(bufferView=k,componentType=5125 if k==2 else 5126,count=len(a),type='SCALAR'if k==2 else 'VEC3')
  if k==0:ac.update(min=a.min(0).tolist(),max=a.max(0).tolist())
  acs.append(ac)
 g=dict(asset=dict(version='2.0',generator='Q1/e2 independent random authored calibration shape'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,NORMAL=1),indices=2,material=0)])],materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[.55,.62,.71,1],metallicFactor=0,roughnessFactor=.9))],buffers=[dict(byteLength=len(buf))],bufferViews=vs,accessors=acs)
 j=json.dumps(g,separators=(',',':')).encode();j+=b' '*(-len(j)%4);b=struct.pack('<4sII',b'glTF',2,28+len(j)+len(buf))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\x00')+buf;path.write_bytes(b)
def raster(T):
 # Actual pixel-center triangle union, all physical triangles (no drawing an
 # analytic silhouette). Integer x/y centers are the declared image units.
 m=np.zeros((SIZE,SIZE),np.uint8)
 for t in T:
  a,b,c=t[:,:2];den=cross2(b-a,c-a)
  if abs(den)<1e-12:continue
  x0=max(0,int(np.ceil(min(a[0],b[0],c[0]))));x1=min(SIZE-1,int(np.floor(max(a[0],b[0],c[0]))));y0=max(0,int(np.ceil(min(a[1],b[1],c[1]))));y1=min(SIZE-1,int(np.floor(max(a[1],b[1],c[1]))))
  if x0>x1 or y0>y1:continue
  yy,xx=np.mgrid[y0:y1+1,x0:x1+1];u=((xx-a[0])*(c[1]-a[1])-(yy-a[1])*(c[0]-a[0]))/den;v=((b[0]-a[0])*(yy-a[1])-(b[1]-a[1])*(xx-a[0]))/den;inside=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9);m[y0:y1+1,x0:x1+1][inside]=1
 return m
def visible(p,n,M,T):
 # Exact full-triangle depth evaluation at projected marker coordinates. A
 # marker's barycentric surface point must be on the foremost visible face,
 # not merely inside a mask. Reject grazing/tangent features.
 if n@M[2]<=.14:return False
 q=p@M.T+[240.,240.,0.];a,b,c=T[:,0],T[:,1],T[:,2];AB=b[:,:2]-a[:,:2];AC=c[:,:2]-a[:,:2];den=cross2(AB,AC);ok=abs(den)>1e-12
 u=np.full(len(T),-10.);v=u.copy();r=q[:2]-a[:,:2];u[ok]=cross2(r[ok],AC[ok])/den[ok];v[ok]=cross2(AB[ok],r[ok])/den[ok];cover=(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
 if not cover.any():return False
 z=a[:,2]+u*(b[:,2]-a[:,2])+v*(c[:,2]-a[:,2]);return bool(abs(np.max(z[cover])-q[2])<.15)
def split(a):
 if min(abs(a-v)for v in [20,110,200,290])<=5:return 'val'
 if min(abs(a-v)for v in [65,155,245,335])<=5:return 'test'
 if min(abs(a-v)for v in [20,110,200,290,65,155,245,335])<=10:return 'guard'
 return 'train'
def scene(seed):
 gd=np.random.default_rng(seed);cr=np.random.default_rng(seed+101);nr=np.random.default_rng(seed+303);dr=np.random.default_rng(seed+707);TGT=D/f'seed-{seed}';TGT.mkdir(exist_ok=False)
 N=int(gd.choice([44,48,52]));R=int(gd.choice([21,23,25]));a,b,h=gd.uniform([80,68,125],[112,100,151]);offx,offz=gd.uniform(-14,14,2);phase0=float(gd.uniform(0,2*np.pi));coef=gd.uniform(-.115,.115,7);harm=gd.uniform(0,2*np.pi,7);phis=np.linspace(0,2*np.pi,N,endpoint=False);lat=np.linspace(-np.pi/2,np.pi/2,R+2)[1:-1]
 def row(t):
  rad=np.cos(t)*(1+coef[0]*np.cos(2*t)+coef[1]*np.sin(3*t));q=phis+phase0
  xx=rad*(1+coef[2]*np.cos(3*q+harm[2])+coef[3]*np.sin(2*q+harm[3]+.8*t));zz=rad*(1+coef[4]*np.sin(q+harm[4]+t)+coef[5]*np.cos(4*q+harm[5]));return np.c_[offx*np.sin(t)+a*xx*np.cos(q),np.full(N,h*np.sin(t)),offz*np.sin(t)+b*zz*np.sin(q)]
 P=np.r_[np.concatenate([row(t)for t in lat]),[[-offx,-h,-offz],[offx,h,offz]]];F=[]
 for j in range(R-1):
  for k in range(N):
   i=j*N+k;l=j*N+(k+1)%N;m=(j+1)*N+(k+1)%N;n=(j+1)*N+k;F.extend([[i,l,m],[i,m,n]])
 for k in range(N):F.extend([[R*N,k,(k+1)%N],[R*N+1,(R-1)*N+(k+1)%N,(R-1)*N+k]])
 F=np.asarray(F,int);vol=np.sum(P[F[:,0]]*np.cross(P[F[:,1]],P[F[:,2]]))/6
 if vol<0:F=F[:,[0,2,1]]
 E=np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1);U,cnt=np.unique(E,axis=0,return_counts=True);assert np.all(cnt==2)and len(P)-len(U)+len(F)==2
 np.savez_compressed(TGT/'mesh.npz',verts=P,faces=F);glb(P,F,TGT/'mesh.glb')
 def point(phi,v):
  phi=phi%(2*np.pi);ui=phi*N/(2*np.pi);k=int(ui)%N;s=ui-int(ui);q=np.clip((v-lat[0])/(lat[1]-lat[0]),0,R-1-1e-8);j=int(q);t=q-j;m=2*(j*N+k)
  i=j*N+k;l=j*N+(k+1)%N;k2=(j+1)*N+(k+1)%N;z=(j+1)*N+k
  if t<=s:ids=[i,l,k2];weights=[1-s,s-t,t];ii=m
  else:ids=[i,k2,z];weights=[1-t,s,t-s];ii=m+1
  point=np.asarray(weights)@P[ids];f=F[ii];n=np.cross(P[f[1]]-P[f[0]],P[f[2]]-P[f[0]]);n/=np.linalg.norm(n);return point,n
 markers=[]
 for s,ang in enumerate([0,90,180,270]):
  offset=gd.uniform(-7,7)
  for k,phi in enumerate(np.radians(np.array([-28,0,28])+ang+offset)):
   for j,v in enumerate(np.array([-.75,-.22,.27,.72])+gd.uniform(-.035,.035,4)):
    p,n=point(phi,v);markers.append(dict(id=f's{s}-{k}-{j}',region=s,role='camera'if(k+j)%2==0 else 'check',phi=float(phi),v=float(v),xyz=p.tolist()))
 nom=np.arange(0,360,5);ph=np.radians(nom);A=cr.uniform(-1,1,3);B=cr.uniform(-1,1,3);jitter=sum(A[i]*np.sin((i+1)*ph)+B[i]*(np.cos((i+1)*ph)-1)for i in range(3));mag=cr.uniform(3.2,5.8);jitter*=mag/max(abs(jitter));actual=nom+jitter;assert np.all(np.diff(actual)>0);roster=[dict(frame=i,nominal=float(v),split=split(v))for i,v in enumerate(nom)]
 mats=[basis(v)for v in actual];tris=[project(P,v)[F]for v in actual];masks=np.array([raster(t)for t in tris]);np.savez_compressed(TGT/'masks.npz',masks=masks)
 sig=float(nr.uniform(.12,.32));noise=nr.normal(0,sig,(72,len(markers),2));single=int(dr.integers(0,4));mp=dr.uniform([7,.025,-np.pi],[10,.05,np.pi]);multi=sorted(map(int,dr.choice(4,3,replace=False)));dm=dr.uniform([9,5,.04,-np.pi,-np.pi],[15,9,.065,np.pi,np.pi]);factors=dr.uniform(.83,1.17,4)
 obs={};truthpos={}
 for scenario in ['rigid','single-region-slide','multi-region-inconsistent']:
  rows=[];ptActual=[]
  for f,t in enumerate(ph):
   for k,m in enumerate(markers):
    phi=m['phi'];v=m['v'];reg=m['region']
    if scenario=='single-region-slide' and reg==single:
     phi+=np.radians(mp[0]*np.sin(t+mp[2])*np.sin(t/2)**2);v+=(np.pi/2)*mp[1]*np.sin(2*t)*np.sin(t/2)**2
    if scenario=='multi-region-inconsistent' and reg in multi:
     phi+=np.radians(factors[reg]*(dm[0]*(np.sin(t+dm[3])-np.sin(dm[3]))+dm[1]*(np.sin(2*t+dm[4])-np.sin(dm[4]))));v+=(np.pi/2)*dm[2]*np.sin(t+dm[3])*np.sin(t/2)**2
    p,n=point(phi,v);seen=visible(p,n,mats[f],tris[f]);ptActual.append(dict(frame=f,id=m['id'],xyz=p.tolist(),visible=bool(seen)))
    if seen:xy=project(p,actual[f])[:2]+noise[f,k];rows.append(dict(frame=f,id=m['id'],region=reg,role=m['role'],xy=xy.tolist()))
  obs[scenario]=rows;truthpos[scenario]=ptActual
 truth=dict(seed=seed,parameters=dict(N=N,R=R,a=a,b=b,height=h,offX=offx,offZ=offz,phase0=phase0,shapeHarmonics=coef.tolist(),cameraHarmonicA=A.tolist(),cameraHarmonicB=B.tolist(),actualNoiseSigma=sig,singleSector=single,singleDrift=mp.tolist(),multiSectors=multi,multiDrift=dm.tolist(),sectorFactors=factors.tolist()),actualYaw=actual.tolist(),jitter=jitter.tolist(),markers=markers,markerTruePositions=truthpos,vertices=len(P),triangles=len(F),badEdges=int((cnt!=2).sum()),meshSHA=hashlib.sha256((TGT/'mesh.glb').read_bytes()).hexdigest())
 data=dict(seed=seed,imageSize=[SIZE,SIZE],origin=origin.tolist(),roster=roster,markerDefinitions=[{k:m[k]for k in ['id','region','role']}for m in markers],scenarios=obs)
 (TGT/'truth.json').write_text(json.dumps(truth,separators=(',',':')));(TGT/'observed.json').write_text(json.dumps(data,separators=(',',':')))
 print(seed,'V/T',len(P),len(F),'jitter max',float(abs(jitter).max()),'marker counts',[(k,len(v))for k,v in obs.items()],flush=True)
 return (seed,TGT,P,F,masks,obs,nom,actual)
scenes=[scene(seed)for seed in PR['source_seeds']]
board=Image.new('RGB',(6*171,4*156+39),'#163042');d=ImageDraw.Draw(board);d.text((6,5),'Q1/e2 FOUR NEW ORIGINAL GEOMETRIES / ACTUAL TRIANGLE MASKS + SEVERE SURFACE MARKER SLIPS',fill='white')
for row,(seed,dir,P,F,masks,obs,nom,actual)in enumerate(scenes):
 for k,f in enumerate([0,13,24,36,49,61]):
  a=np.where(masks[f,:, :,None],np.array([177,191,203]),np.array([235,237,236])).astype(np.uint8);im=Image.fromarray(a);dr=ImageDraw.Draw(im)
  for o in obs['multi-region-inconsistent']:
   if o['frame']!=f:continue
   x,y=o['xy'];col=['#b12b47','#147e8c','#3655cd','#d68014'][o['region']];dr.ellipse([x-4,y-4,x+4,y+4],fill=col,outline='#000000'if o['role']=='camera'else '#ffffff')
  x=k*171;y=39+row*156;d.text((x+4,y+1),f'S{seed} θ{actual[f]:.1f}',fill='white');board.paste(im.crop((60,55,420,425)).resize((169,139)),(x,y+15))
board.save(D/'new-source-fixture-board.jpg',quality=93)
receipt=dict(preregisterSHA=hashlib.sha256((D/'preregister.json').read_bytes()).hexdigest(),solverSHA=hashlib.sha256((D/'solver.py').read_bytes()).hexdigest(),sources={str(seed):{n:hashlib.sha256((dir/n).read_bytes()).hexdigest()for n in ['mesh.npz','mesh.glb','masks.npz','truth.json','observed.json']}for seed,dir,*_ in scenes})
(D/'source-freeze.json').write_text(json.dumps(receipt,indent=1));print('source freeze',hashlib.sha256((D/'source-freeze.json').read_bytes()).hexdigest())
