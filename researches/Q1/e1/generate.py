"""Completely independent original geometric fixture: explicit mesh (no donor
geometry), actual projected triangle source masks, true rigid source cameras
and marker visibility from a genuine 3D ray/triangle locator."""
from pathlib import Path
import json,struct,hashlib,math
import numpy as np,cv2,vtk
from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;N=48;R=23;SIZE=480
phis=np.linspace(0,2*np.pi,N,endpoint=False);lat=np.linspace(-np.pi/2,np.pi/2,R+2)[1:-1]
def ring_coords(v,phi):
 r=np.cos(v)*(1+.11*np.cos(2*v));u=phi
 fac=1+.115*np.cos(3*u+.3)+.074*np.sin(2*u-.6)+.054*np.sin(4*u+.5*v)
 x=13*np.sin(v)+100*r*fac*np.cos(u);z=-7*np.sin(2*v)+82*r*(1+.13*np.sin(u+v)+.07*np.cos(3*u))*np.sin(u);y=145*np.sin(v)
 return np.c_[x,y+np.zeros_like(x),z]
P=np.concatenate([ring_coords(v,phis)for v in lat]);F=[]
for j in range(R-1):
 for k in range(N):
  a=j*N+k;b=j*N+(k+1)%N;c=(j+1)*N+(k+1)%N;d=(j+1)*N+k
  F.extend([[a,b,c],[a,c,d]])
bot=len(P);top=bot+1;P=np.r_[P,[[-13,-145,0.],[13,145,0.]]]
for k in range(N):
 F.extend([[bot,k,(k+1)%N],[top,(R-1)*N+(k+1)%N,(R-1)*N+k]])
F=np.asarray(F,int);vol=np.sum(P[F[:,0]]*np.cross(P[F[:,1]],P[F[:,2]]))/6
if vol<0:F=F[:,[0,2,1]]
Nf=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);Nf/=np.linalg.norm(Nf,axis=1)[:,None]
edge=np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1);eu,count=np.unique(edge,axis=0,return_counts=True);assert np.all(count==2)
np.savez_compressed(D/'known_original_mesh.npz',verts=P,faces=F)
# independent standard GLB exact indexed authored solid (converted raw ydown to y-up)
pp=P*np.array([.001,-.001,.001]);ff=F[:,[0,2,1]];norm=np.zeros_like(pp);tri=pp[ff];c=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
for i in (0,1,2):np.add.at(norm,ff[:,i],c)
norm/=np.linalg.norm(norm,axis=1)[:,None];arr=[pp.astype('<f4'),norm.astype('<f4'),ff.astype('<u4').ravel()];buf=b'';views=[];acs=[]
for i,x in enumerate(arr):
 views.append(dict(buffer=0,byteOffset=len(buf),byteLength=x.nbytes));buf+=x.tobytes();a=dict(bufferView=i,componentType=(5125 if i==2 else 5126),count=len(x),type=('SCALAR' if i==2 else 'VEC3'))
 if i==0:a.update(min=x.min(0).tolist(),max=x.max(0).tolist())
 acs.append(a)
g=dict(asset=dict(version='2.0',generator='Independent asymmetric calibration solid'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0,name='Original asymmetric reference solid')],meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,NORMAL=1),indices=2,material=0)])],materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[.68,.7,.73,1],metallicFactor=0,roughnessFactor=.9))],accessors=acs,bufferViews=views,buffers=[dict(byteLength=len(buf))]);j=json.dumps(g,separators=(',',':')).encode();j+=b' '*(-len(j)%4);data=struct.pack('<4sII',b'glTF',2,28+len(j)+len(buf))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\x00')+buf;(D/'known_original_mesh.glb').write_bytes(data)
# Actual triangle interpolated physical marker points; on uniform UV ring cells,
# choose exact barycentric combination corresponding to one of the two triangles.
def surface(phi,v):
 phi=phi%(2*np.pi);ui=phi*N/(2*np.pi);k=int(ui)%N;s=ui-int(ui);h=(v-lat[0])/(lat[1]-lat[0]);h=np.clip(h,0,R-1-1e-8);r=int(h);t=h-r;a=r*N+k;b=r*N+(k+1)%N;c=(r+1)*N+(k+1)%N;d=(r+1)*N+k
 if t<=s:ii=[a,b,c];w=np.array([1-s,s-t,t])
 else:ii=[a,c,d];w=np.array([1-t,s,t-s])
 pt=w@P[ii];nn=np.cross(P[ii[1]]-P[ii[0]],P[ii[2]]-P[ii[0]]);nn/=np.linalg.norm(nn)
 # Match global outward orientation using actual source topology, not radial
 # approximation. Signed volume winding may flip original triangles.
 face=F[2*(r*N+k)+(0 if t<=s else 1)];nf=np.cross(P[face[1]]-P[face[0]],P[face[2]]-P[face[0]]);nf/=np.linalg.norm(nf)
 return pt,nf
markers=[]
for reg,az in enumerate([0,90,180,270]):
 for k,ofs in enumerate([-28,0,28]):
  for i,v in enumerate([-.72,-.22,.27,.71]):
   phi=np.radians(az+ofs);point,n=surface(phi,v)
   markers.append(dict(id=f'sector{reg}-{k}-{i}',region=reg,role='camera'if (k+i)%2==0 else 'check',phi=float(phi),v=v,point=point.tolist()))
# One actual VTK cell locator on exact indexed solid. Semantic marker point
# visible only if outside face points toward camera AND actual nearest 3D hit
# coincides with that point (not a projected occluded mark).
poly=vtk.vtkPolyData();pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(P,deep=True));poly.SetPoints(pts);cells=vtk.vtkCellArray();cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,3*len(F)+1,3,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(F.reshape(-1).astype('int64'),deep=True));poly.SetPolys(cells);loc=vtk.vtkStaticCellLocator();loc.SetDataSet(poly);loc.BuildLocator()
t0=vtk.mutable(0.);out=[0.]*3;pc=[0.]*3;si=vtk.mutable(0);ci=vtk.mutable(0);cell=vtk.vtkGenericCell()
def basis(a):
 a=np.radians(a);return np.array([[np.cos(a),0,-np.sin(a)],[0,1.,0],[np.sin(a),0,np.cos(a)]])
def proj(p,a):return p@basis(a).T+np.array([240,240,0])
def visible(p,n,a):
 d=basis(a)[2];x=loc.IntersectWithLine(p+d*600,p-d*600,1e-8,t0,out,pc,si,ci,cell);return bool(x) and np.linalg.norm(np.array(out)-p)<.35 and n@d>.14
def role(a):
 vr=[30,120,210,300];tr=[60,150,240,330]
 if min(abs(a-v)for v in vr)<=5:return 'val'
 if min(abs(a-v)for v in tr)<=5:return 'test'
 if min(abs(a-v)for v in vr+tr)<=10:return 'guard'
 return 'train'
nom=np.arange(0,360,5);ph=np.radians(nom);jitter=3.2*np.sin(ph)+1.8*np.sin(2*ph)-1.4*np.sin(3*ph);actual=nom+jitter
cam=[dict(frame=i,nominal=float(a),split=role(a))for i,a in enumerate(nom)];print('source split',{k:sum(r['split']==k for r in cam)for k in ['train','val','test','guard']},flush=True)
masks=[];clays={}
for i,a in enumerate(actual):
 p=proj(P,a);xy=np.rint(p[:,:2]*16).astype(np.int32);m=np.zeros((SIZE,SIZE),np.uint8)
 for t in F:cv2.fillConvexPoly(m,xy[t],1,lineType=cv2.LINE_8,shift=4)
 masks.append(m)
 # Small actual triangle projection view, depth-sorted opaque faces and
 # geometric normals. Only explanatory visual; true mask is the union.
 if i in [0,6,12,18,24,36,54,66]:
  z=p[F,2].mean(1);im=Image.new('RGB',(SIZE,SIZE),'#dfdfdb');dr=ImageDraw.Draw(im);L=np.array([-.4,-.65,.75]);L/=np.linalg.norm(L);c=np.clip(115+110*np.maximum(0,Nf@L),0,255).astype(int)
  for t in np.argsort(z):dr.polygon([tuple(v)for v in p[F[t],:2]],fill=(int(c[t]),int(c[t]),int(c[t])))
  clays[i]=im
np.savez_compressed(D/'source_masks.npz',masks=np.array(masks))
rng=np.random.default_rng(18372);noise=rng.normal(0,.15,(len(nom),len(markers),2));obs={};truepos={}
for scenario in ['rigid','single-region-slide','multi-region-inconsistent']:
 records=[];positions=[]
 for i,a in enumerate(actual):
  t=ph[i]
  for k,m in enumerate(markers):
   phi=m['phi'];v=m['v'];rr=m['region']
   if scenario=='single-region-slide' and rr==0:
    phi+=np.radians(8*np.sin(t+.6)*np.sin(t/2)**2);v+=.035*np.sin(2*t)*np.sin(t/2)**2
   if scenario=='multi-region-inconsistent' and rr<3:
    phi+=np.radians(12*np.sin(t)+9*np.sin(2*t));v+=.055*np.sin(t+.7)*np.sin(t/2)**2
   p,n=surface(phi,v);vis=visible(p,n,a);positions.append(dict(frame=i,id=m['id'],point=p.tolist(),visible=bool(vis)))
   if not vis:continue
   u=proj(p,a)[:2]+noise[i,k];records.append(dict(frame=i,id=m['id'],region=rr,role=m['role'],xy=u.tolist()))
 obs[scenario]=records;truepos[scenario]=positions
 print(scenario,len(records),flush=True)
(D/'observed_input.json').write_text(json.dumps(dict(imageSize=[SIZE,SIZE],origin=[240.,240.],roster=cam,markerDefinitions=[{k:m[k]for k in ['id','region','role']}for m in markers],scenarios=obs),separators=(',',':')))
(D/'known_truth.json').write_text(json.dumps(dict(yaw=actual.tolist(),jitter=jitter.tolist(),restMarkers=markers,scenarioActualMarkerPoints=truepos,triangles=len(F),vertices=len(P),closed=bool(np.all(count==2)),sourceMeshSHA=hashlib.sha256(data).hexdigest()),separators=(',',':')))
# Actual known geometry and pixel source marker observations visualized.
fs=[0,6,12,18,24,36,54,66];board=Image.new('RGB',(8*142,4*146+30),'#1b3141');dr=ImageDraw.Draw(board);dr.text((5,4),'ORIGINAL REAL INDEXED SOLID / RIGID SOURCE / ONE-REGION SLIDE / THREE-REGION SLIDE (same silhouettes)',fill='white')
for j,f in enumerate(fs):
 dr.text((j*142+3,17),f'{nom[f]:03d} / true {actual[f]:.1f}',fill='white')
 im=clays[f];board.paste(im.resize((142,142),Image.Resampling.LANCZOS),(j*142,30))
 for k,scenario in enumerate(obs,1):
  a=im.copy();d=ImageDraw.Draw(a)
  for rec in obs[scenario]:
   if rec['frame']!=f:continue
   x,y=rec['xy'];col=['#db0340','#04beac','#1549d4','#dd8d0a'][rec['region']];d.ellipse([x-4,y-4,x+4,y+4],fill=col,outline=('black' if rec['role']=='camera' else 'white'))
  board.paste(a.resize((142,142),Image.Resampling.LANCZOS),(j*142,30+k*146))
board.save(D/'actual-synthetic-source-board.jpg',quality=93)
