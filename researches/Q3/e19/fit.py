"""Fit from one observation packet only. Direct cubic guide vs reusable variable-pitch helix."""
import json,hashlib,time,math
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d,binary_erosion,distance_transform_edt
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from PIL import Image
import render
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def read():
 o=D/'observation';r=json.load(open(o/'packet.json'));S=r['res'];span=r['span_m'];px=span/S
 masks=[]
 for i in range(4):
  p=o/f'train-{i}-mask.png';assert sha(p)==r['mask_hashes'][p.name];masks.append(np.asarray(Image.open(p))>0)
 good=np.stack([a.any(1)for a in masks]);common=np.flatnonzero(good.all(0));full=np.flatnonzero(good.any(0));assert len(common)/len(full)>.8
 first,last=int(full[0]),int(full[-1]);spanrows=last-first;rows=np.arange(first,last+1);ss=(rows-first)/spanrows
 hp=[];hn=[]
 for m in masks:
  u=np.array([np.flatnonzero(m[i])[[0,-1]]for i in common]);hn.append(-(u[:,0]-S/2)*px);hp.append((u[:,1]+1-S/2)*px)
 hp,hn=np.array(hp).T,np.array(hn).T;half=(hp+hn)/2;mid=(hp-hn)/2
 u=np.array([render.basis(*v)[[0,2],0] for v in r['train_views']]);c=np.linalg.lstsq(u,mid.T,rcond=None)[0].T
 L=np.c_[u[:,0]**2,2*u[:,0]*u[:,1],u[:,1]**2];q=np.linalg.lstsq(L,(half*half).T,rcond=None)[0].T;Q=q[:,[0,1,1,2]].reshape(-1,2,2)
 eig,V=np.linalg.eigh(Q);floor=(.5*px)**2;eig0=eig.copy();eig=np.maximum(eig,floor);Q=(V*eig[:,None,:])@V.transpose(0,2,1)
 center=np.stack([np.interp(rows,common,c[:,k])for k in range(2)],axis=1)
 QQ=np.stack([np.interp(rows,common,Q[:,i,j])for i in range(2)for j in range(2)],axis=1).reshape(-1,2,2);QQ=gaussian_filter1d(QQ,2,axis=0,mode='nearest')
 # Common positive axis density; source visible geometry only.
 ref=gaussian_filter1d(center,2,axis=0,mode='nearest');rate=np.sqrt(1+np.sum((np.gradient(ref,ss,axis=0)/(spanrows*px))**2,axis=1))+.5
 arc=np.r_[0,np.cumsum((rate[1:]+rate[:-1])*.5*np.diff(ss))];arc/=arc[-1]
 knots=np.interp(np.linspace(0,1,20),arc,ss)
 stations=np.interp(np.linspace(0,1,50)[1:-1],arc,ss);assert len(stations)==48
 y0=(S/2-(first+.5))*px;y1=(S/2-(last+.5))*px
 ds=(ss>=.50)&(ss<=.94);axis=np.linalg.lstsq(np.c_[np.ones(ds.sum()),ss[ds]],center[ds],rcond=None)[0]
 np.savez_compressed(D/'observations-private.npz',s=ss,c=center,Q=QQ,stations=stations,y0=y0,y1=y1,phase_axis=axis)
 meta={'common_rows':len(common),'observed_union_rows':len(full),'common_fraction':len(common)/len(full),'support_ellipse_eigen_floor_count':int((eig0<floor).sum()),'support_center_fit_error_mm':float(np.mean(abs(c@u.T-mid))*1000),'observation_packet_sha':sha(o/'packet.json'),'fit_coordinate_arrays_sha':sha(D/'observations-private.npz'),'guide_knots':20,'ring_count':48}
 return r,masks,ss,center,QQ,stations,knots,y0,y1,meta
def direct(s,c,knots,sigma):
 z=gaussian_filter1d(c,sigma,axis=0,mode='nearest')if sigma else c
 q=np.stack([np.interp(knots,s,z[:,i])for i in range(2)],axis=1)
 return CubicSpline(knots,q,axis=0,bc_type='natural')
def spiral(s,c,seed):
 t=(s-.45)/.55;mask=s>=.45;tt=t[mask];yy=c[mask];calls=0
 def design(t,p):
  n,b,r=p;phi=2*np.pi*n*(t+b*(t*t-t));amp=1-(1-r)*t
  return np.c_[np.ones(len(t)),t,amp*np.cos(phi),amp*np.sin(phi)]
 def solve(p):
  X=design(tt,p);coef=np.linalg.lstsq(X,yy,rcond=None)[0];return coef,X@coef-yy
 def fun(p):
  nonlocal calls;calls+=1;return solve(p)[1].ravel()
 rs=least_squares(fun,seed,bounds=([.75,-.8,.02],[5,.8,1.25]),max_nfev=40,ftol=1e-7,xtol=1e-7,gtol=1e-7)
 coef,err=solve(rs.x)
 return lambda z:design(np.clip((z-.45)/.55,0,1),rs.x)@coef,rs.x,coef,calls,int(rs.nfev),float(np.sqrt(np.mean(err**2))*1000)
def mesh(centerf,s,Q,stations,y0,y1):
 x=stations;cc=centerf(x);phi=np.arange(10)*2*np.pi/10;u=np.c_[np.cos(phi),np.sin(phi)];M=np.stack([np.interp(x,s,Q[:,i,j])for i in range(2)for j in range(2)],axis=1).reshape(-1,2,2);eig,V=np.linalg.eigh(M);assert np.all(eig>0)
 S=(V*np.sqrt(eig)[:,None,:])@V.transpose(0,2,1);w=cc[:,None,:]+np.einsum('nij,kj->nki',S,u)
 yy=y0+(y1-y0)*x;P=np.stack([w[:,:,0],np.broadcast_to(yy[:,None],w[:,:,0].shape),w[:,:,1]],axis=-1).reshape(-1,3);end=centerf(np.asarray([0.,1.]));P=np.vstack([P,[end[0,0],y0,end[0,1]],[end[1,0],y1,end[1,1]]])
 G=[]
 for j in range(len(x)-1):
  for i in range(10):
   a=j*10+i;b=j*10+(i+1)%10;G.extend([[a,b,b+10],[a,b+10,a+10]])
 for i in range(10):G.extend([[480,(i+1)%10,i],[481,470+i,470+(i+1)%10]])
 F=np.asarray(G,int);assert P.shape==(482,3) and F.shape==(960,3) and np.isfinite(P).all()
 return P,F
def score(a,b):
 ea=a&~binary_erosion(a);eb=b&~binary_erosion(b)
 return {'IoU':float((a&b).sum()/(a|b).sum()),'contour_px':float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())/2)}
def main():
 d,m,s,c,Q,x,k,y0,y1,meta=read();S,span=d['res'],d['span_m'];allrec={}
 # Common exact mask distances cached for train source (same objective).
 ea=[a&~binary_erosion(a)for a in m];da=[distance_transform_edt(~a)for a in ea]
 for arm in 'AB':
  t=time.monotonic();meshsec=0.;optimizersec=0.;rassec=0.;rows=[];best=None;array=[]
  proposals=[0,.5,1,1.5,2,2.5,3,4,5,6,8,10,12]if arm=='A'else[[3,0,.25]]+[[a,b,.25] for a in [1.5,2.5,3.5,4.5]for b in [-.5,0,.5]]
  prior=direct(s,c,k,2)
  for i,prop in enumerate(proposals):
   if time.monotonic()-t>=60:break
   q=time.monotonic()
   if arm=='A':
    fun=direct(s,c,k,prop);control={'sigma_px':prop,'linear_controls':20*2,'nonlinear_calls':0}
   else:
    helix,par,coef,calls,nfev,err=spiral(s,c,prop)
    def fun(z):
     z=np.asarray(z);a=np.clip((z-.45)/.07,0,1);a=a*a*(3-2*a);return prior(z)*(1-a[:,None])+helix(z)*a[:,None]
    control={'seed':prop,'optimized_turns':float(par[0]),'pitch_beta':float(par[1]),'end_radius_ratio':float(par[2]),'train_center_fit_RMS_mm':err,'nonlinear_calls':calls,'nfev':nfev,'distal_linear_controls':8,'proximal_generic_knots':20}
   sec0=time.monotonic()-q;optimizersec+=sec0;q=time.monotonic()
   P,F=mesh(fun,s,Q,x,y0,y1);sec1=time.monotonic()-q;meshsec+=sec1;q=time.monotonic();rt=[]
   for j,v in enumerate(d['train_views']):
    ma,*_=render.render(P,F,*v,span,S);eb=ma&~binary_erosion(ma)
    rt.append({'IoU':float((m[j]&ma).sum()/(m[j]|ma).sum()),'contour_px':float((da[j][eb].mean()+distance_transform_edt(~eb)[ea[j]].mean())/2)})
   sec2=time.monotonic()-q;rassec+=sec2;co=float(np.mean([a['contour_px']for a in rt]));io=float(np.mean([a['IoU']for a in rt]));rr={'index':i,'control':control,'mean_train_contour_px':co,'mean_train_IoU':io,'views':rt,'optimizer_seconds':sec0,'mesh_seconds':sec1,'raster_seconds':sec2}
   rows.append(rr);key=(co,-io,i)
   if best is None or key<best[0]:best=(key,P,F,rr,fun(s), (par,coef)if arm=='B'else None)
  assert len(rows)==13,'60s budget exhausted before all matched proposals; fail matched claim'
  _,P,F,row,cl,params=best
  np.savez_compressed(D/f'{arm}-geometry-private.npz',P=P,F=F,centerline=cl,phase_parameters=np.asarray(params[0])if params else np.empty(0),phase_coeff=np.asarray(params[1])if params else np.empty((0,2)))
  allrec[arm]={'selected':row,'actual_proposals':len(rows),'all_proposals':rows,'P_count':len(P),'triangle_count':len(F),'fit_wall_seconds':time.monotonic()-t,'optimizer_seconds':optimizersec,'mesh_seconds':meshsec,'raster_seconds':rassec,'geometry_sha':sha(D/f'{arm}-geometry-private.npz')}
  print(arm,row,allrec[arm]['fit_wall_seconds'],flush=True)
 save(D/'fit-receipt.json',{'capture':meta,'arms':allrec})
if __name__=='__main__':main()
