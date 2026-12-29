"""Both fitters read only actual training packet; no source truth or source shape imports."""
import sys,json,time,hashlib,importlib.util,collections,math
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d,binary_erosion,distance_transform_edt
from PIL import Image
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('render',D/'render-common.py');ren=importlib.util.module_from_spec(spec);spec.loader.exec_module(ren)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def score(a,b):
 ea=a&~binary_erosion(a);eb=b&~binary_erosion(b);return {'IoU':float((a&b).sum()/(a|b).sum()),'contour_px':float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())/2)}
def edges(F):
 e=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);U,ii,ct=np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True);return U,ct,e[ii[ct==1]]
def loops(F):
 U,ct,bd=edges(F);assert ct.max()<=2;d={int(a):int(b)for a,b in bd};assert len(d)==len(bd);seen=set();L=[]
 for i in sorted(d):
  if i in seen:continue
  rr=[i];seen.add(i)
  while d[rr[-1]]!=i:
   j=d[rr[-1]];assert j not in seen;rr.append(j);seen.add(j)
  L.append(np.asarray(rr))
 return L
def signed(a):
 q=a[:,1:];return float(np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1)))
def zipper(P,F,inner,C):
 assert signed(P[inner])*signed(C)>0
 aa=P[inner,1:]-P[inner,1:].mean(0);bb=C[:,1:]-C[:,1:].mean(0);i=int(np.argmax((bb/np.linalg.norm(bb,axis=1,keepdims=True))@(aa[0]/np.linalg.norm(aa[0]))));order=np.roll(np.arange(len(C)),-i);Q=C[order]
 def cum(a):z=np.linalg.norm(np.roll(a,-1,axis=0)-a,axis=1);return np.r_[0,np.cumsum(z)/z.sum()]
 s,t=cum(P[inner]),cum(Q);i=j=0;n=len(inner);m=len(C);N=len(P);G=[]
 while i<n or j<m:
  a=int(inner[i%n]);b=int(inner[(i+1)%n]);u=N+j%m;v=N+(j+1)%m
  if i==n or (j<m and t[j+1]<=s[i+1]):G.append([u,v,a]);j+=1
  else:G.append([u,b,a]);i+=1
 return np.r_[P,Q],np.r_[F,np.array(G)],np.arange(N,N+m),order
class Obs:
 def __init__(self):
  self.packet=json.load(open(D/'observation/packet.json'));self.C=[np.asarray(x)for x in self.packet['cuff_P']];self.W=[np.asarray(x)for x in self.packet['cuff_W']];self.cuts=self.packet['cuts'];self.masks=[np.array(Image.open(D/'observation'/f'train-{i}-mask.png'))>0 for i in range(4)];self.axes=[];self.obs=[]
  for i,t in enumerate(ren.train):
   th=np.deg2rad(t);up=np.array([np.sin(th),-np.cos(th)]);self.axes.extend([up,-up]);mask=self.masks[i];ix=np.where(mask.any(0))[0];xs=(ix+.5-ren.S/2)*ren.span/ren.S+ren.center[0];hi=[];lo=[]
   for x in ix:
    z=np.where(mask[:,x])[0];hi.append((ren.S/2-(z.min()+.5))*ren.span/ren.S+ren.center[1:]@up);lo.append(-((ren.S/2-(z.max()+.5))*ren.span/ren.S+ren.center[1:]@up))
   self.obs.append((xs,np.asarray(hi),np.asarray(lo)))
  self.axes=np.array(self.axes);p=np.arctan2(self.axes[:,1],self.axes[:,0]);M=self.design(p);ridge=np.diag([0,0,0,.025,.025,.08,.08]);self.calc=np.linalg.solve(M.T@M+ridge,M.T)
 def design(self,phi):
  return np.stack([np.ones_like(phi),np.cos(phi),np.sin(phi),np.cos(2*phi),np.sin(2*phi),np.cos(3*phi),np.sin(3*phi)],axis=-1)
 def support(self,x):
  return np.stack([v for xs,a,b in self.obs for v in (np.interp(x,xs,a),np.interp(x,xs,b))],axis=-1)
 def coeff(self,x,smoo=True):
  h=self.support(x);coe=h@self.calc.T
  # Same physical axial smoothing scale 2.7mm, no hidden target.
  if smoo:coe=gaussian_filter1d(coe,.0027/np.median(np.diff(x)),axis=0,mode='nearest')
  p=np.linspace(0,2*np.pi,128,endpoint=False);m=self.design(p)
  for r in coe:
   k=m[:,3:]@(r[3:]*np.array([-3,-3,-8,-8]));neg=max(0.,-k.min())
   if neg>r[0]*.8:r[3:]*=max(0.,r[0]*.8/neg)
   assert r[0]>.003
  return coe
 def cuff_sample(self,side,phi):
  # True supplied cuff support normal sampled by its exact convex support polygon. 
  C=self.C[side];u=np.c_[np.cos(phi),np.sin(phi)];Y=C[:,1:];p=Y.mean(0);v=Y-p
  ang=np.arctan2(v[:,1],v[:,0]);s=np.argsort(ang);ang=ang[s];Y=Y[s];a=np.r_[ang[-1]-2*np.pi,ang,ang[0]+2*np.pi];r=np.r_[Y[-1:],Y,Y[:1]]
  phi=((phi+np.pi)%(2*np.pi))-np.pi
  return np.c_[np.interp(phi,a,r[:,0]),np.interp(phi,a,r[:,1])]
 def continuous(self,x,K):
  phi=np.arange(K)*2*np.pi/K;co=self.coeff(x);h=co@self.design(phi).T
  der=np.stack([np.zeros_like(phi),-np.sin(phi),np.cos(phi),-2*np.sin(2*phi),2*np.cos(2*phi),-3*np.sin(3*phi),3*np.cos(3*phi)],axis=-1)
  hp=co@der.T;u=np.c_[np.cos(phi),np.sin(phi)];t=np.c_[-np.sin(phi),np.cos(phi)];yz=h[:,:,None]*u+hp[:,:,None]*t
  # Hard observed true cuff shape at interface, smoothly release over common 18 mm support.
  for side,cut in enumerate(self.cuts):
   a=np.clip(np.abs(x-cut)/.018,0,1);a=a*a*(3-2*a);yz=yz*a[:,None,None]+self.cuff_sample(side,phi)[None,:,:]*(1-a[:,None,None])
  return np.concatenate([np.broadcast_to(x[:,None,None],(len(x),K,1)),yz],axis=2)
 def make(self,rings):
  R,K,_=rings.shape;P=rings.reshape(-1,3);F=[]
  for i in range(R-1):
   for j in range(K):
    a=i*K+j;b=i*K+(j+1)%K;c=b+K;d=a+K;F.extend([(a,b,c),(a,c,d)])
  F=np.array(F,int);L=loops(F);assert len(L)==2
  for side,cut in enumerate(self.cuts):
   L=loops(F);l=min(L,key=lambda rr:abs(P[rr,0].mean()-cut));P,F,z,o=zipper(P,F,l,self.C[side])
   if side==0:cuff0=z;o0=o
   else:cuff1=z;o1=o
  L=loops(F);assert len(L)==2 and {len(x)for x in L}=={len(cuff0),len(cuff1)}
  return P,F,[cuff0,cuff1],[o0,o1]
 def train_score(self,P,F):
  r=[score(self.masks[i],ren.render(P,F,t)[0])for i,t in enumerate(ren.train)]
  return float(np.mean([x['contour_px']for x in r])),float(np.mean([x['IoU']for x in r])),r
 def dense_retopo(self,high,x,K=16):
  # Actual piecewise interp of independent high carrier ring coordinates (64 normal angles).
  hx=high[:,0,0];assert K==16 and high.shape[1]==64;sel=np.arange(K)*4;out=np.empty((len(x),K,3));out[:,:,0]=x[:,None]
  for i,k in enumerate(sel):
   for v in (1,2):out[:,i,v]=np.interp(x,hx,high[:,k,v])
  return out
 def density(self,x,h):
  # Same robust observed support curvature metric. Alpha proposals fixed before fit.
  d=np.linalg.norm(np.gradient(np.gradient(h,x,axis=0),x,axis=0),axis=1);d=gaussian_filter1d(d,1.0,mode='nearest');m=np.median(d[d>0]);cap=np.quantile(d,.95);z=1+np.sqrt(np.minimum(d,cap)/max(m,1e-9));c=np.r_[0,np.cumsum((z[1:]+z[:-1])*.5*np.diff(x))];return c/c[-1]
 def weights(self,P,cuffs,order):
  w=[]
  for side in range(2):
   C=self.C[side];Y=C[:,1:];p=Y.mean(0);phi=np.arctan2(Y[:,1]-p[1],Y[:,0]-p[0]);ang=np.arctan2(P[:,2]-p[1],P[:,1]-p[0]);dist=np.abs(((ang[:,None]-phi[None,:]+np.pi)%(2*np.pi))-np.pi);ix=dist.argmin(1);w.append(self.W[side][ix])
  s=np.clip((P[:,0]+.035)/.070,0,1);s=s*s*(3-2*s);W=(1-s[:,None])*w[0]+s[:,None]*w[1]
  for side in range(2):W[cuffs[side]]=self.W[side][order[side]]
  return W
def quality(P,F):
 E,c,bd=edges(F);ar=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1);return {'T':len(F),'V':len(P),'boundary':len(bd),'nonmanifold':int((c>2).sum()),'degenerate':int((ar<1e-12).sum()),'Euler':len(P)-len(E)+len(F),'min_area_mm2':float(ar.min()*1e6)}
def main():
 o=Obs();t=time.monotonic();obsX=np.linspace(o.cuts[0]+.002,o.cuts[1]-.002,65);U=np.linspace(0,1,15)[1:-1];base=np.linspace(o.cuts[0],o.cuts[1],15)[1:-1]
 rec={'scope':'Observation-only training masks and declared cuff+rig. Equal proposal count/caps, same source-visible support Fourier and native weighting, one direct and one high->low.','arms':{}}
 for arm in 'AB':
  start=time.monotonic();dense=None;ds=0.;dr=0.
  if arm=='A':
   x=obsX;den=o.density(x,o.support(x));fit=lambda x:o.continuous(x,16)
  else:
   q=time.monotonic();hx=np.linspace(o.cuts[0]+.002,o.cuts[1]-.002,53);dense=o.continuous(hx,64);hp,hf,hcu,ho=o.make(dense);sc=o.train_score(hp,hf);ds=time.monotonic()-q;hW=o.weights(hp,hcu,ho);np.savez_compressed(D/'B-dense.npz',P=hp,F=hf,W=hW,cuff0=hcu[0],cuff1=hcu[1],order0=ho[0],order1=ho[1],rings=dense);save(D/'B-dense-receipt.json',{'actual_high_mesh':quality(hp,hf),'pretransfer_training_contour_px':sc[0],'pretransfer_training_IoU':sc[1],'train':sc[2],'dense_sculpt_wall_seconds':ds,'sha':sha(D/'B-dense.npz'),'source_truth_read':False})
   x=hx;h=np.max(dense[:,:,1:]@o.axes.T,axis=1);den=o.density(x,h);fit=lambda x:o.dense_retopo(dense,x)
  props=[(0.,0.)]+[(a,s)for a in [.25,.5,.75,1.]for s in [-.004,0.,.004]];e=[];best=None
  for i,(a,s)in enumerate(props):
   if time.monotonic()-start>=60:break
   xi=(1-a)*base+a*np.interp(U,den,x)+s*np.sin(np.pi*U);assert np.all(np.diff(xi)>0) and xi[0]>o.cuts[0]and xi[-1]<o.cuts[1]
   q=time.monotonic();rings=fit(xi);P,F,cu,order=o.make(rings);q0=time.monotonic()-q;dr+=q0
   q=time.monotonic();cost,iou,rows=o.train_score(P,F);rs=time.monotonic()-q;e.append({'proposal':i,'alpha':a,'shift_m':s,'axial_stations':xi.tolist(),'mean_contour_px':cost,'mean_IoU':iou,'mesh_compute_seconds':q0,'raster_seconds':rs})
   key=(cost,-iou,i)
   if best is None or key<best[0]:best=(key,P,F,cu,order,rings,rows,xi)
  assert best is not None
  key,P,F,cu,order,rings,rows,xi=best;W=o.weights(P,cu,order);np.savez_compressed(D/(arm+'-geometry.npz'),P=P,F=F,W=W,cuff0=cu[0],cuff1=cu[1],order0=order[0],order1=order[1],rings=rings)
  rec['arms'][arm]={'actual_low':quality(P,F),'proposal_count':len(e),'selected_proposal':key[2],'train_contour_px':key[0],'train_IoU':-key[1],'train':rows,'proposals':e,'dense_sculpt_seconds':ds,'direct_or_retopology_seconds':dr,'arm_total_wall_seconds':time.monotonic()-start,'geometry_sha':sha(D/(arm+'-geometry.npz'))}
  print(arm,rec['arms'][arm]['actual_low'],len(e),key,flush=True)
 rec['total_wall_seconds']=time.monotonic()-t;save(D/'fit-receipt.json',rec)
if __name__=='__main__':main()
