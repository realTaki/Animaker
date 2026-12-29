"""Actual six-mask observed variable ellipse vs positive asymmetric support dual."""
import sys,json,time,hashlib,importlib.util
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d,binary_erosion,distance_transform_edt
from PIL import Image
import render
D=Path(__file__).resolve().parent;E14=Path(sys.argv[1]);spec=importlib.util.spec_from_file_location('common',E14/'fit.py');common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sm(z,s):return gaussian_filter1d(z,s,axis=0,mode='nearest') if s else z
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
def designs(phi):
 return np.stack([np.ones_like(phi),np.cos(2*phi),np.sin(2*phi),np.cos(3*phi),np.sin(3*phi),np.cos(4*phi),np.sin(4*phi)],axis=-1)
def derivative(phi):
 return np.stack([np.zeros_like(phi),-2*np.sin(2*phi),2*np.cos(2*phi),-3*np.sin(3*phi),3*np.cos(3*phi),-4*np.sin(4*phi),4*np.cos(4*phi)],axis=-1)
def main():
 o=D/'observation';d=json.load(open(o/'packet.json'));S,span=d['res'],d['span_m'];px=span/S;r=np.load(o/'rig-only.npz');c=np.load(o/'cuffs.npz');assert sha(o/'rig-only.npz')==d['rig_sha'] and sha(o/'cuffs.npz')==d['cuff_sha'];C=[c[f'P{i}'][:,[1,2,0]]for i in range(2)];CW=[c[f'W{i}']for i in range(2)]
 low=C[0][:,0].max()+.002;high=C[1][:,0].min()-.002;xi=np.linspace(low,high,24)
 masks=[]
 for i in range(6):
  p=o/f'train-{i}-mask.png';assert sha(p)==d['mask_hashes'][p.name];masks.append(np.asarray(Image.open(p))>0)
 commonrows=np.flatnonzero(np.stack([x.any(1)for x in masks]).all(0));ys=(S/2-(commonrows+.5))*px;sort=np.argsort(ys);ys=ys[sort];rows=commonrows[sort];assert ys[0]<low and ys[-1]>high
 hp=[];hn=[]
 for mask in masks:
  a=np.array([np.flatnonzero(mask[i])[[0,-1]]for i in rows]);hp.append((a[:,1]+1-S/2)*px);hn.append(-(a[:,0]-S/2)*px)
 hp,hn=np.array(hp).T,np.array(hn).T;half=(hp+hn)/2;mid=(hp-hn)/2;u=np.array([render.basis(*a)[[2,0],0]for a in d['train_views']]);cen=np.linalg.lstsq(u,mid.T,rcond=None)[0].T
 dirs=np.vstack([u,-u]);ph=np.arctan2(dirs[:,1],dirs[:,0]);h=np.c_[hp,hn]-cen@dirs.T
 M=designs(ph);ridge=np.diag([0,.025,.025,.08,.08,.15,.15]);coef=h@np.linalg.solve(M.T@M+ridge,M.T).T
 L=np.c_[u[:,0]**2,2*u[:,0]*u[:,1],u[:,1]**2];a=np.linalg.lstsq(L,(half**2).T,rcond=None)[0].T;Q=a[:,[0,1,1,2]].reshape(-1,2,2);eg,V=np.linalg.eigh(Q);floor=(.5*px)**2;eg0=eg.copy();eg=np.maximum(eg,floor);Q=(V*eg[:,None,:])@V.transpose(0,2,1)
 # Only exact source-visible rows and centers in fitter output.
 phi=np.arange(32)*2*np.pi/32;U=np.c_[np.cos(phi),np.sin(phi)];T=np.c_[-np.sin(phi),np.cos(phi)]
 test=np.linspace(0,2*np.pi,256,endpoint=False);G=designs(test);cv=np.array([1,-3,-3,-8,-8,-15,-15])
 def interp(z):
  shape=z.shape[1:];a=z.reshape(len(z),-1);return np.stack([np.interp(xi,ys,a[:,i])for i in range(a.shape[1])],axis=1).reshape((len(xi),)+shape)
 def cuffpts(side):
  Y=C[side][:,1:];mid=Y.mean(0);z=Y-mid;ph=np.arctan2(z[:,1],z[:,0]);ii=np.argsort(ph);a=ph[ii];Y=Y[ii];a=np.r_[a[-1]-2*np.pi,a,a[0]+2*np.pi];Y=np.r_[Y[-1:],Y,Y[:1]];q=((phi+np.pi)%(2*np.pi))-np.pi;return np.stack([np.interp(q,a,Y[:,k])for k in range(2)],axis=1)
 def make(Y):
  for side in range(2):
   a=smooth(abs(xi-C[side][:,0].mean())/.018);Y=Y*a[:,None,None]+cuffpts(side)[None,:,:]*(1-a[:,None,None])
  rings=np.concatenate([np.broadcast_to(xi[:,None,None],(24,32,1)),Y],axis=2);P=rings.reshape(-1,3);F=[]
  for i in range(23):
   for j in range(32):
    q=i*32+j;b=i*32+(j+1)%32;F.extend([[q,b,b+32],[q,b+32,q+32]])
  F=np.asarray(F,int);cu=[];order=[]
  for side in range(2):
   ls=common.loops(F);l=min(ls,key=lambda x:abs(P[x,0].mean()-C[side][:,0].mean()));P,F,z,o=common.zipper(P,F,l,C[side]);cu.append(z);order.append(o)
  assert len(P)==890 and len(F)==1658 and sorted(map(len,common.loops(F)))==[50,72]
  return P,F,cu,order
 def weights(P,cu,order):
  names=list(r['joints']);j=[names.index(n)for n in ['Hips','Spine','Chest']];y=r['bind'][j,1,3]-r['origin'][1];l=P[:,0]
  a=smooth((l-y[0])/(y[1]-y[0]));b=smooth((l-y[1])/(y[2]-y[1]));W=np.zeros((len(P),len(names)));W[:,j[0]]=1-a;W[:,j[1]]=a*(1-b);W[:,j[2]]=a*b
  for i in range(2):
   Y=C[i][:,1:];z=Y-Y.mean(0);ph=np.arctan2(z[:,1],z[:,0]);zz=P[:,1:]-Y.mean(0);ang=np.arctan2(zz[:,1],zz[:,0]);dist=abs((ang[:,None]-ph[None,:]+np.pi)%(2*np.pi)-np.pi);q=(1-smooth(abs(l-C[i][:,0].mean())/.018))[:,None];W=(1-q)*W+q*CW[i][dist.argmin(1)]
  # Common exact top-4 for reconstructed interiors, cuff source rows restored exactly.
  J=np.argsort(-W,axis=1,kind='stable')[:,:4];WW=np.zeros_like(W);np.put_along_axis(WW,J,np.take_along_axis(W,J,axis=1),axis=1);lost=float(np.max(W.sum(1)-WW.sum(1)));WW/=WW.sum(1,keepdims=True)
  for i in range(2):WW[cu[i]]=CW[i][order[i]]
  return WW,lost
 ea=[x&~binary_erosion(x)for x in masks];da=[distance_transform_edt(~x)for x in ea];out={}
 for name in 'AB':
  start=time.monotonic();rowsr=[];best=None;geom=ras=0.
  for i,s in enumerate([0,.5,1,1.5,2,2.5,3,4,5,6,8,10,12]):
   if time.monotonic()-start>=60:break
   t=time.monotonic();c0=interp(sm(cen,s));protected=0;minratio=1
   if name=='A':
    q=interp(sm(Q,s));e,v=np.linalg.eigh(q);assert np.all(e>0);S0=(v*np.sqrt(e)[:,None,:])@v.transpose(0,2,1);Y=c0[:,None,:]+np.einsum('nij,kj->nki',S0,U)
   else:
    H=interp(sm(coef,s));assert np.all(H[:,0]>.003)
    for h0 in H:
     # Strict positivity and positive radius of curvature over the fixed dense angular grid.
     base=h0[0];h=G[:,1:]@h0[1:];cur=G[:,1:]@(h0[1:]*cv[1:]);low=min(h.min(),cur.min());scale=min(1.,.95*base/max(-low,1e-15))
     if scale<1.:protected+=1;h0[1:]*=scale
     v=(G@h0).min()/base;cr=(G@(h0*cv)).min()/base;assert min(v,cr)>.0499;minratio=min(minratio,v,cr)
    h0=H@designs(phi).T;hp0=H@derivative(phi).T;Y=c0[:,None,:]+h0[:,:,None]*U+hp0[:,:,None]*T
   P,F,cu,order=make(Y);q=time.monotonic();geom+=q-t;Pw=P[:,[2,0,1]]
   rv=[]
   for j,v in enumerate(d['train_views']):
    ma,*_=render.render(Pw,F,*v,span,S);eb=ma&~binary_erosion(ma);rv.append({'IoU':float((masks[j]&ma).sum()/(masks[j]|ma).sum()),'contour_px':float((da[j][eb].mean()+distance_transform_edt(~eb)[ea[j]].mean())/2)})
   q1=time.monotonic()-q;ras+=q1;cost=float(np.mean([x['contour_px']for x in rv]));iou=float(np.mean([x['IoU']for x in rv]));rr={'proposal':i,'sigma_px':s,'train_mean_contour_px':cost,'train_mean_IoU':iou,'support_guarded_rings':protected,'min_support_radius_ratio':minratio,'section_compute_seconds':q-t,'raster_seconds':q1,'views':rv};rowsr.append(rr);key=(cost,-iou,i)
   if best is None or key<best[0]:best=(key,P,F,cu,order,rr)
  assert len(rowsr)==13;key,P,F,cu,order,rr=best;W,lost=weights(P,cu,order);P=P[:,[2,0,1]];np.savez_compressed(D/(name+'-geometry.npz'),P=P,F=F,W=W,cuff0=cu[0],cuff1=cu[1],order0=order[0],order1=order[1])
  out[name]={'selected':rr,'proposal_count':len(rowsr),'proposals':rowsr,'actual_low':common.quality(P,F),'geometry_sha':sha(D/(name+'-geometry.npz')),'fit_wall_seconds':time.monotonic()-start,'geometry_seconds':geom,'raster_seconds':ras,'max_pre_top4_weight_removed':lost};print(name,out[name]['selected'],out[name]['actual_low'],out[name]['fit_wall_seconds'],flush=True)
 save(D/'fit-receipt.json',{'observation_packet_sha':sha(o/'packet.json'),'source_common_rows':len(rows),'ellipse_eigen_floor_count':int((eg0<floor).sum()),'actual_common_known_cuffs':[50,72],'arms':out})
if __name__=='__main__':main()
