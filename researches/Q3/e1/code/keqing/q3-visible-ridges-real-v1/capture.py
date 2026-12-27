from pathlib import Path
import sys,json
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).parent
sys.path.insert(0,str(D.parent/'q3-real-v1'))
from raster import private_local
sys.path.insert(0,str(D))
from photometry import SIZE,SC,TRAIN,HELD,camera,render,color
P,F=private_local(D.parent/'private-tail-source.npz')
def clip(P,F):
 v=[];g=[];cache={};cut=-.08
 def add(q):
  k=tuple(np.round(q,10))
  if k not in cache:cache[k]=len(v);v.append(q)
  return cache[k]
 for face in F:
  poly=P[face];r=[]
  for a,b in zip(poly,np.roll(poly,-1,axis=0)):
   da,db=cut-a[1],cut-b[1]
   if da>=0:r.append(a)
   if da*db<0:
    q=a+da/(da-db)*(b-a);q[1]=cut;r.append(q)
  for j in range(1,len(r)-1):
   q=np.array([r[0],r[j],r[j+1]])
   if np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))>1e-11:
    idx=list(map(add,q))
    if len(set(idx))==3:g.append(idx)
 v=np.asarray(v);v[:,1]+=.16;g=np.asarray(g,np.int32)
 e=np.concatenate([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]);a=csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(v),len(v)))
 n,ids=connected_components(a,directed=False);assert n==4
 return v,g,ids
PALETTE=np.array([[225,63,64],[65,195,83],[65,122,229],[229,180,55],[242,240,238]],np.uint8)
def visible(v,f,ids,ang):
 cam=camera(*ang);m,z,n=render(v,f,cam)
 ms=[];zs=[]
 for k in range(4):
  a,b,_=render(v,f[ids[f[:,0]]==k],cam);ms.append(a);zs.append(b)
 ms=np.array(ms);zs=np.array(zs);assert np.array_equal(ms.any(0),m) and np.array_equal(zs.max(0),z)
 vi=zs.argmax(0);vi[~m]=4
 return m,vi,ms,color(m,n,[-.45,.65,.85])
ELEV=[(yaw,27 if i%2==0 else -27)for i,(yaw,_)in enumerate(TRAIN)]
def landmarks(v,f,ids):
 inc={}
 for i,face in enumerate(f):
  for a,b in zip(face,np.roll(face,-1)):
   k=tuple(sorted((int(a),int(b))));inc.setdefault(k,[]).append(i)
 t=v[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-15)
 selected=[]
 for k in range(4):
  sub=v[ids==k];lo,hi=float(sub[:,1].min()),float(sub[:,1].max())
  bins=[[]for i in range(4)]
  for e,ff in inc.items():
   if len(ff)!=2 or ids[e[0]]!=k:continue
   a,b=v[list(e)];p=(a+b)*.5;q=float(np.degrees(np.arccos(np.clip(n[ff[0]]@n[ff[1]],-1.,1.))))
   if q<20:continue
   bin=min(3,int(np.floor((p[1]-lo)/(hi-lo)*4)))
   assert bin>=0
   bins[bin].append((q,float(np.linalg.norm(a-b)),e,p))
  for j,ls in enumerate(bins):
   if not ls:continue
   q,l,e,p=sorted(ls,key=lambda a:(-a[0],-a[1],a[2]))[0]
   selected.append({'marker':f'C{k}H{j}','label':k,'bin':j,'P':p,'dihedralDeg':q,'edge':e,'edgeLengthMm':l*1000})
 return selected
def exact_visible(v,f,P,cam,vis,k):
 q=v@cam.T;p=P@cam.T
 # Source exact continuous point visibility, ray intersection against every true source triangle.
 t=q[f];u=t[:,1,:2]-t[:,0,:2];w=t[:,2,:2]-t[:,0,:2];d=p[:2]-t[:,0,:2]
 det=u[:,0]*w[:,1]-u[:,1]*w[:,0];ok=np.abs(det)>1e-12;s=np.where(ok,det,1.)
 b=(d[:,0]*w[:,1]-d[:,1]*w[:,0])/s;c=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/s;a=1-b-c
 ok&=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)
 if not ok.any():return None
 zz=np.sum(np.c_[a,b,c]*t[:,:,2],axis=1);depth=float(np.max(zz[ok]))
 if abs(p[2]-depth)>1e-5:return None
 uv=p[:2]*[SC,-SC]+SIZE/2;x,y=np.floor(uv).astype(int)
 if not(0<=x<SIZE and 0<=y<SIZE and vis[y,x]==k):return None
 return [int(x),int(y)]
def marker_capture(v,f,ids,markers,angles):
 ret=[];rgb=[]
 for i,ang in enumerate(angles):
  _,vi,_,im=visible(v,f,ids,ang);cam=camera(*ang)
  marks={}
  for lm in markers:
   p=exact_visible(v,f,lm['P'],cam,vi,lm['label'])
   if p is not None:marks[lm['marker']]=p
  ret.append({'view':i,'angle':list(ang),'camera':cam.tolist(),'marks':marks})
  rgb.append(im)
 return ret,rgb
if __name__=='__main__':
 v,f,ids=clip(P,F);assert (len(v),len(f))==(135,219)
 mark=landmarks(v,f,ids)
 for arm,ang in [('H',TRAIN),('E',ELEV)]:
  obs,rgb=marker_capture(v,f,ids,mark,ang)
  for i,im in enumerate(rgb):Image.fromarray(im).save(D/f'train/{arm}-{i:02}.png')
  (D/f'train/{arm}-observations.json').write_text(json.dumps({'markers':[m['marker']for m in mark],'size':SIZE,'scale':SC,'views':obs,'scope':'actual source-assisted visible persistent surface-edge marker IDs/pixels only; no hidden positions, normals, depth or amodal observations'},indent=1))
 print('selected markers',len(mark),'observed pixel counts',*[sum(len(x['marks'])for x in marker_capture(v,f,ids,mark,ang)[0])for ang in [TRAIN,ELEV]])
