"""Known actual geometry-only contact/visibility reconnaissance, no authored source normal read/use."""
from pathlib import Path
import json,numpy as np
from PIL import Image, ImageDraw, ImageFont
D=Path(__file__).resolve().parent;S=Path(__import__('os').environ['ANIMAKER_BARBARA_PRIVATE_SOURCE']).resolve()
SIZE=720;SC=1350.;PITCH=[(35,10),(105,5),(175,-10),(245,8),(315,-5)]
def world(p):return p[:,[0,2,1]]*[1,1,-1]-[0,1.4,0]
def camera(yaw,pitch):
 a,b=np.deg2rad([yaw,pitch]);r=np.array([np.cos(a),0,-np.sin(a)]);f=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]);u=np.cross(f,r);return np.stack([r,u,f])
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def geom():
 arr=json.loads((S/'private-geometry-arrays.json').read_text());rc=json.loads((S/'private-component-receipt.json').read_text());br=next(o for o in rc['objects']if o['name']=='Body')
 brs=br['groups'][0]['components'];objs=[];P=[];F=[];labels=[];off=0
 for o in arr:
  p=world(np.asarray(o['P'],float));f=np.asarray(o['I'],int)
  ids=np.full(len(f),4,int)
  if o['name']=='Body':
   for i in range(4):ids[np.asarray(brs[i]['triangle_indices'],int)]=i
  P.append(p);F.append(f+off);labels.append(ids);off+=len(p)
 return np.concatenate(P),np.concatenate(F),np.concatenate(labels)
def smooth(P,F,I):
 # Smooth within each actual component over real equal-position duplicates, never geometry-weld across components.
 output=np.empty((len(F),3,3));t=P[F];fn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 for k in sorted(set(I)):
  choose=np.flatnonzero(I==k);p=t[choose].reshape(-1,3);keys=np.round(p,7);_,iv=np.unique(keys,axis=0,return_inverse=True);n=np.zeros((iv.max()+1,3));np.add.at(n,iv,np.repeat(fn[choose],3,axis=0));output[choose]=unit(n)[iv].reshape(-1,3,3)
 return output
def nearest(q,T,N):
 # Exact closest point on any actual triangle, interpolate geometric host corner normals.
 a=T[:,0];u=T[:,1]-a;v=T[:,2]-a;w=q-a
 uv=(u*v).sum(1);uu=(u*u).sum(1);vv=(v*v).sum(1);wu=(w*u).sum(1);wv=(w*v).sum(1);den=uu*vv-uv*uv
 b=(wu*vv-wv*uv)/np.maximum(den,1e-30);c=(wv*uu-wu*uv)/np.maximum(den,1e-30);x=a+b[:,None]*u+c[:,None]*v
 dist=np.linalg.norm(x-q,axis=1);dist[(b<0)|(c<0)|(b+c>1)|(den<1e-20)]=np.inf;weights=np.c_[1-b-c,b,c]
 for i,j in [(0,1),(1,2),(2,0)]:
  a=T[:,i];u=T[:,j]-a;s=np.clip(((q-a)*u).sum(1)/np.maximum((u*u).sum(1),1e-30),0,1);x=a+s[:,None]*u;d=np.linalg.norm(x-q,axis=1);better=d<dist
  dist[better]=d[better];weights[better]=0;weights[better,i]=1-s[better];weights[better,j]=s[better]
 k=int(np.argmin(dist));p=np.sum(T[k]*weights[k,:,None],axis=0);n=unit(np.sum(N[k]*weights[k,:,None],axis=0));return float(dist[k]),p,n,k
def raster(P,F,I,N,cam,light=None):
 q=P@cam.T;uv=q[:,:2]*[SC,-SC]+SIZE/2;z=np.full((SIZE,SIZE),-np.inf);vi=np.full((SIZE,SIZE),5,np.int16);nn=np.zeros((SIZE,SIZE,3));V=N@cam.T;light=unit(np.array([-.45,.65,.85])if light is None else np.asarray(light,float))
 for tri,k,a in zip(F,I,V):
  p=uv[tri];lo=np.maximum(np.floor(p.min(0)).astype(int),0);hi=np.minimum(np.ceil(p.max(0)).astype(int),SIZE-1)
  if np.any(lo>hi):continue
  x0,y0=lo;x1,y1=hi;X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);u=p[1]-p[0];v=p[2]-p[0];det=u[0]*v[1]-u[1]*v[0]
  if abs(det)<1e-12:continue
  dx,dy=X-p[0,0],Y-p[0,1];b=(dx*v[1]-dy*v[0])/det;c=(u[0]*dy-u[1]*dx)/det;aa=1-b-c;dep=aa*q[tri[0],2]+b*q[tri[1],2]+c*q[tri[2],2];zz=z[y0:y1+1,x0:x1+1];m=(aa>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(dep>zz)
  na=unit(aa[:,:,None]*a[0]+b[:,:,None]*a[1]+c[:,:,None]*a[2]);na=np.where(na[:,:,2:]<0,-na,na)
  zz[m]=dep[m];nn[y0:y1+1,x0:x1+1][m]=na[m];vi[y0:y1+1,x0:x1+1][m]=k
 rgb=np.full((SIZE,SIZE,3),[242,240,238],np.uint8);m=vi<5;x=.42+.58*np.maximum(nn[m]@light,0);base=np.where((vi[m]<4)[:,None],[166,147,204],[187,180,182]);rgb[m]=np.round(x[:,None]*base).astype(np.uint8)
 return vi,z,rgb,nn
if __name__=='__main__':
 P,F,I=geom();N=smooth(P,F,I);t=P[F];rows=[];active={}
 for child in [0,1,2,3]:
  for host in ([1]if child==0 else [0]if child==1 else [0,1]):
   c=np.flatnonzero(I==child);h=np.flatnonzero(I==host);corn=t[c].reshape(-1,3);cn=N[c].reshape(-1,3)
   unique,j=np.unique(np.round(corn,7),axis=0,return_index=True);corn=corn[j];cn=cn[j]
   result=[nearest(p,t[h],N[h])for p in corn];dd=np.array([x[0]for x in result]);dot=np.array([np.dot(cn[k],x[2])for k,x in enumerate(result)]);a=(dd<=.008)&(dot>=np.cos(np.deg2rad(45)))
   rows.append({'child':int(child),'host':int(host),'actualWeldedChildVertices':len(corn),'minDistanceMm':float(dd.min()*1000),'p10DistanceMm':float(np.percentile(dd,10)*1000),'within2mm':int((dd<=.002).sum()),'within5mm':int((dd<=.005).sum()),'within8mm':int((dd<=.008).sum()),'within8Compatible45':int(a.sum()),'compatibleP95AngleDeg':float(np.percentile(np.degrees(np.arccos(np.clip(dot[a],-1,1))),95))if a.any()else None})
   active[(int(child),int(host))]=corn[a]
 print(rows,flush=True)
 W=240;H=265;board=Image.new('RGB',(len(PITCH)*W,2*H+55),(248,248,246));dr=ImageDraw.Draw(board);ft=ImageFont.truetype('DejaVuSans.ttf',15);fs=ImageFont.truetype('DejaVuSans.ttf',11)
 dr.text((8,4),'Actual Barbara natural hair geometry-only proximity preflight; no authored normals or held views.',font=ft,fill='black')
 dr.text((8,25),'Top neutral area normals. Bottom true visible component-ID and near-compatible cap/curl vertex projections.',font=fs,fill='black')
 pal=np.array([[172,137,215],[78,155,212],[68,190,104],[225,165,62],[190,184,186],[242,240,238]],np.uint8)
 # actual foreground, determine geometric proximity *pixel* visibility via depth buffer and same physical component.
 for i,a in enumerate(PITCH):
  cam=camera(*a);vi,z,rgb,_=raster(P,F,I,N,cam);ids=Image.fromarray(pal[vi]);ov=ImageDraw.Draw(ids)
  for (child,host),A in active.items():
   q=A@cam.T;uv=q[:,:2]*[SC,-SC]+SIZE/2;xy=np.floor(uv).astype(int);n=0
   for j,(x,y)in enumerate(xy):
    if 0<=x<SIZE and 0<=y<SIZE and vi[y,x]==child and abs(z[y,x]-q[j,2])<=.003:
     n+=1;ov.ellipse((x-3,y-3,x+3,y+3),fill=(250,252,40),outline=(80,60,20))
   next(r for r in rows if r['child']==child and r['host']==host).setdefault('approxDepthVisibleCompatibleCounts',[]).append(n)
  x=i*W;dr.text((x+5,55),str(a),font=fs,fill='black')
  board.paste(Image.fromarray(rgb).resize((W,W)),(x,73));board.paste(ids.resize((W,W)),(x,73+H))
 board.save(D/'actual-root-proximity-preflight.jpg',quality=91)
 (D/'contact-preflight.json').write_text(json.dumps({'scope':'actual known physical source geometry only, component-local equal-position area normals, no authored source normals; visibility approximate pixel+3mm depth only, not reconstruction truth','views':PITCH,'rows':rows},indent=2));print(json.dumps(rows),flush=True)
