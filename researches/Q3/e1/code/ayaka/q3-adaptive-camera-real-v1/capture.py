"""Private actual mesh oracle source renderer; no import from selector/fit."""
from pathlib import Path
import json,sys,time
import numpy as np
from PIL import Image
from photometry import SIZE,SC,camera,normals
D=Path(__file__).parent
def world(P):return np.c_[P[:,0],P[:,2],-P[:,1]]-np.array([0.,1.20,0.])
def source():
 h=np.load(D.parent/'private-hair.npz');raw=h['V'];g=h['F'];labs=h['labels'];comp=[]
 for k in sorted(set(labs[g[:,0]])):
  p=raw[labs==k]
  if np.ptp(p[:,2])>=.18:comp.append(int(k))
 assert len(comp)==4
 ids=np.full(len(raw),4,np.int32)
 for label,k in enumerate(comp):ids[labs==k]=label
 V=[world(raw)];F=[g];I=[ids[g[:,0]]];offset=len(raw)
 for m in json.loads((D.parent/'private-geometry.json').read_text()):
  if 'hair material' in m['name']:continue
  p=world(np.asarray(m['V']));f=np.asarray(m['F'],np.int32)
  V.append(p);F.append(f+offset);I.append(np.full(len(f),4,np.int32));offset+=len(p)
 P=np.concatenate(V);F=np.concatenate(F);I=np.concatenate(I)
 H=world(raw)
 # Source actual physical selected-component edge landmarks, no camera observations consulted.
 inc={}
 for i,face in enumerate(g):
  for a,b in zip(face,np.roll(face,-1)):
   e=tuple(sorted((int(a),int(b))));inc.setdefault(e,[]).append(i)
 t=H[g];N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-15)
 mark=[]
 for k in range(4):
  p=H[ids==k];lo,hi=p[:,1].min(),p[:,1].max();bins=[[]for j in range(4)]
  for e,ff in inc.items():
   if len(ff)!=2 or ids[e[0]]!=k:continue
   a,b=H[list(e)];q=(a+b)*.5;deg=float(np.degrees(np.arccos(np.clip(N[ff[0]]@N[ff[1]],-1.,1.))))
   if deg<20:continue
   j=min(3,int(np.floor((q[1]-lo)/(hi-lo)*4)));assert j>=0
   bins[j].append((deg,float(np.linalg.norm(a-b)),e,q))
  for j,l in enumerate(bins):
   if l:
    deg,ll,e,q=sorted(l,key=lambda a:(-a[0],-a[1],a[2]))[0]
    mark.append({'marker':f'C{k}H{j}','label':k,'bin':j,'P':q,'dihedralDeg':deg,'edge':e})
 stats={'hairVertices':len(raw),'hairTriangles':len(g),'hairComponents':len(set(labs[g[:,0]])),'visibleContextVertices':len(P),'visibleContextTriangles':len(F),'selectedPhysicalComponents':len(comp),'selectedTriangles':int(np.sum(ids[g[:,0]]<4))}
 return P,F,I,mark,stats
def render(P,F,I,cam):
 q=P@cam.T;uv=q[:,:2]*[SC,-SC]+SIZE/2;z=np.full((SIZE,SIZE),-np.inf);N=np.zeros((SIZE,SIZE,3));vi=np.full((SIZE,SIZE),5,np.int16)
 vn=normals(P,F)@cam.T
 for tri,k in zip(F,I):
  p=uv[tri];lo=np.maximum(np.floor(p.min(0)).astype(int),0);hi=np.minimum(np.ceil(p.max(0)).astype(int),SIZE-1)
  if np.any(lo>hi):continue
  x0,y0=lo;x1,y1=hi;X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);u=p[1]-p[0];v=p[2]-p[0];det=u[0]*v[1]-u[1]*v[0]
  if abs(det)<1e-12:continue
  dx,dy=X-p[0,0],Y-p[0,1];b=(dx*v[1]-dy*v[0])/det;c=(u[0]*dy-u[1]*dx)/det;a=1-b-c;depth=a*q[tri[0],2]+b*q[tri[1],2]+c*q[tri[2],2];zz=z[y0:y1+1,x0:x1+1];m=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(depth>zz)
  nn=a[:,:,None]*vn[tri[0]]+b[:,:,None]*vn[tri[1]]+c[:,:,None]*vn[tri[2]];nn/=np.maximum(np.linalg.norm(nn,axis=-1)[:,:,None],1e-15);nn=np.where(nn[:,:,2:]<0,-nn,nn)
  zz[m]=depth[m];N[y0:y1+1,x0:x1+1][m]=nn[m];vi[y0:y1+1,x0:x1+1][m]=k
 rgb=np.full((SIZE,SIZE,3),[242,240,238],np.uint8);l=np.array([-.45,.65,.85]);l/=np.linalg.norm(l)
 m=vi<5;t=.42+.58*np.maximum(N[m]@l,0);base=np.where((vi[m]<4)[:,None],np.array([166,147,204]),np.array([187,180,182]))
 rgb[m]=np.round(t[:,None]*base).astype(np.uint8)
 return vi,rgb
def oracle_visible(P,F,p,cam,vi,k):
 q=P@cam.T;pp=p@cam.T;t=q[F];u=t[:,1,:2]-t[:,0,:2];v=t[:,2,:2]-t[:,0,:2];d=pp[:2]-t[:,0,:2];det=u[:,0]*v[:,1]-u[:,1]*v[:,0];ok=np.abs(det)>1e-12;s=np.where(ok,det,1.)
 b=(d[:,0]*v[:,1]-d[:,1]*v[:,0])/s;c=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/s;a=1-b-c
 ok&=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)
 if not ok.any():return None
 z=np.sum(np.c_[a,b,c]*t[:,:,2],axis=1)
 if abs(pp[2]-np.max(z[ok]))>1e-5:return None
 x,y=np.floor(pp[:2]*[SC,-SC]+SIZE/2).astype(int)
 if not(0<=x<SIZE and 0<=y<SIZE and vi[y,x]==k):return None
 return [int(x),int(y)]
def capture(P,F,I,markers,angle):
 cam=camera(*angle);vi,rgb=render(P,F,I,cam);marks={}
 for m in markers:
  q=oracle_visible(P,F,m['P'],cam,vi,m['label'])
  if q is not None:marks[m['marker']]=q
 return {'angle':list(angle),'camera':cam.tolist(),'marks':marks},rgb
if __name__=='__main__':
 P,F,I,mark,stats=source()
 if sys.argv[1]=='roster':
  p=D/'train/roster.json';assert not p.exists()
  p.write_text(json.dumps({'markers':[m['marker']for m in mark],'size':SIZE,'scale':SC,'scope':'actual visible oracle persistent high-dihedral source edge marker names, no coordinates'},indent=1))
  print('marker roster:',len(mark))
 else:
  arm,idx,yaw,pitch=sys.argv[1:];idx=int(idx);angle=(int(yaw),int(pitch));d=D/f'train/{arm}'
  p=d/f'obs-{idx:02}.json';img=d/f'rgb-{idx:02}.png';assert arm in ['H','M'] and not p.exists() and not img.exists()
  st=time.perf_counter();o,rgb=capture(P,F,I,mark,angle)
  Image.fromarray(rgb).save(img);o['view']=idx;o['captureSeconds']=time.perf_counter()-st
  p.write_text(json.dumps(o,indent=1));print(arm,idx,angle,len(o['marks']),round(o['captureSeconds'],2),flush=True)
