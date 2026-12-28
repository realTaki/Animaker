"""Uses only observations/*/*.png and obs-camera.json. No access to eval-only truth."""
import numpy as np,math,time,json,hashlib,resource,platform
from scipy.optimize import least_squares,lsq_linear
from scipy.special import logsumexp
from scipy.interpolate import BSpline
from PIL import Image
from pathlib import Path
N=32;NPHI=12;SIG=.0075;TEMP=.001
t=np.r_[np.repeat(np.arange(N)/N,NPHI),1.];phi=np.r_[np.tile(np.linspace(0,2*np.pi,NPHI,endpoint=False),N),0.]
I=[]
for i in range(N-1):
 for j in range(NPHI):
  a=i*NPHI+j;b=i*NPHI+(j+1)%NPHI;c=a+NPHI;d=b+NPHI
  I.extend([[a,c,b],[b,c,d]])
for j in range(NPHI):I.append([(N-1)*NPHI+j,N*NPHI,(N-1)*NPHI+(j+1)%NPHI])
I=np.asarray(I,int)
assert len(t)==385 and len(I)==756
cuts=np.array([.375,.6875]);cuts_band=np.digitize(t,cuts)
sample_t=np.r_[t,t[I].mean(1)]
bands=[np.where(sample_t<=cuts[0]+1e-9)[0],np.where((sample_t>=cuts[0]-1e-9)&(sample_t<=cuts[1]+1e-9))[0],np.where(sample_t>=cuts[1]-1e-9)[0]]
def bs(t,n=6):
 K=np.r_[[0]*4,np.linspace(0,1,n-2)[1:-1],[1]*4]
 return BSpline.design_matrix(np.clip(t,0,1),K,3).toarray()
B=bs(t);Bt=bs(t,4);cf=np.cos(phi);sf=.76*np.sin(phi)+.24*np.sin(phi)**2
Pscale=np.array([.35]*12+[.15]*10+[1.2]*4)
lo=np.array([-1.]*12+[.006]*10+[-math.pi]*4);hi=np.array([1.]*12+[.65]*10+[math.pi]*4)
def model(q,derivative=True):
 # 6 x,6 y,5 w,5 d,4 theta, width/depth taper to one unique tip.
 cx=B@q[:6];cy=B@q[6:12];w=B[:,:5]@q[12:17];d=B[:,:5]@q[17:22];theta=Bt@q[22:]
 c=np.cos(theta);s=np.sin(theta);u=cf*w;v=sf*d
 P=np.c_[cx+c*u-s*v,cy+s*u+c*v,.5-t]
 if not derivative:return P
 J=np.zeros((len(t),3,26))
 J[:,0,:6]=B;J[:,1,6:12]=B
 J[:,0,12:17]=(c*cf)[:,None]*B[:,:5];J[:,1,12:17]=(s*cf)[:,None]*B[:,:5]
 J[:,0,17:22]=(-s*sf)[:,None]*B[:,:5];J[:,1,17:22]=(c*sf)[:,None]*B[:,:5]
 J[:,0,22:]=(-s*u-c*v)[:,None]*Bt;J[:,1,22:]=(c*u-s*v)[:,None]*Bt
 return P,J
def samples(q):
 p,j=model(q);return np.concatenate([p,p[I].mean(1)]),np.concatenate([j,j[I].mean(1)])
def dirs(k):
 z=np.linspace(0,2*np.pi,k,endpoint=False);return np.c_[np.cos(z),np.sin(z)]
d32=dirs(32);d96=dirs(96)
def readm(path):return np.array(Image.open(path))
def proj_pixels(m,r,u,cam,center,scale,H):
 y,x=np.where(m)
 return np.c_[((x+.5-320)/scale+(cam-center)@r)/H,((320-y-.5)/scale+(cam-center)@u)/H]
def support(m,D,R,cam,center,scale,H):
 p=proj_pixels(m,R[0],R[1],cam,center,scale,H);assert len(p)>0;return (D@p.T).max(axis=1)
def raster(P,J,R,w=176,scale=130,offset=None):
 # normalized camera-space depth z-buffer. Only candidate mesh geometry, not source.
 if offset is None:offset=np.array([w/2,w/2])
 v=P@R.T;xy=np.stack([offset[0]+scale*v[:,0],offset[1]-scale*v[:,1]],1);z=v[:,2]
 pp=np.c_[xy,z];buf=np.full((w,w),-np.inf)
 for tri in J:
  A,B,C=pp[tri]
  x0=max(0,int(np.floor(min(A[0],B[0],C[0]))));x1=min(w-1,int(np.ceil(max(A[0],B[0],C[0]))));y0=max(0,int(np.floor(min(A[1],B[1],C[1]))));y1=min(w-1,int(np.ceil(max(A[1],B[1],C[1]))))
  if x0>x1 or y0>y1:continue
  den=(B[1]-C[1])*(A[0]-C[0])+(C[0]-B[0])*(A[1]-C[1])
  if abs(den)<1e-10:continue
  xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
  u=((B[1]-C[1])*(xx-C[0])+(C[0]-B[0])*(yy-C[1]))/den
  v=((C[1]-A[1])*(xx-C[0])+(A[0]-C[0])*(yy-C[1]))/den
  ww=1-u-v;zz=u*A[2]+v*B[2]+ww*C[2];sl=buf[y0:y1+1,x0:x1+1]
  hit=(u>=-1e-8)&(v>=-1e-8)&(ww>=-1e-8)&(zz>sl);sl[hit]=zz[hit]
 return buf
def observe_candidate_visibility(q,R):
 p=model(q,False);s=np.concatenate([p,p[I].mean(1)]);d=raster(p,I,R);v=s@R.T
 xi=np.floor(88+130*v[:,0]).astype(int);yi=np.floor(88-130*v[:,1]).astype(int)
 # Sample point is visible if z agrees with the candidate z-buffer at a one-pixel neighborhood.
 # Conservative relative tolerance 0.02 patch height; source depth never referenced.
 best=np.full(len(s),np.inf);z=v[:,2]
 for dy in [-1,0,1]:
  for dx in [-1,0,1]:
   x=xi+dx;y=yi+dy;ok=(x>=0)&(x<176)&(y>=0)&(y<176)
   zz=d[y[ok],x[ok]]
   delta=np.abs(z[ok]-zz)
   best[ok]=np.minimum(best[ok],delta)
 vis=best<=.022
 results=[];fallback=[]
 for ix in bands:
  j=ix[vis[ix]]
  if len(j)<5:
   j=ix[np.argsort(best[ix])[:min(7,len(ix))]];fallback.append(True)
  else:fallback.append(False)
  results.append(j)
 return results,fallback
def observed_initial(dir,rec):
 cam=np.array(rec['camera_target']);center=np.array(rec['center']);scale=rec['scale'];H=rec['height']
 tt=np.linspace(.025,.975,40)
 zz=center[2]+H*(.5-tt)
 cx=[];cy=[];wx=[];wy=[]
 for k in [0,2]:
  m=readm(dir/f'{k:02d}-global.png')>0;rr=rec['fit'][k];R=np.asarray(rr['view_rotation_R'])
  # Slice at observed vertical image height; obtain extent midpoint and halfwidth from pixel mask only.
  data=[]
  for z in zz:
   row=round(320-scale*(z-cam[2])-.5);row=int(np.clip(row,0,639))
   xs=np.where(m[max(0,row-2):min(640,row+3)].any(0))[0]
   if len(xs):
    r=(xs+.5-320)/scale+(cam-center)@R[0]
    data.append((.5*(r.min()+r.max())/H, .5*(r.max()-r.min())/H))
   else:data.append((np.nan,np.nan))
  d=np.asarray(data);ok=np.isfinite(d[:,0]);assert ok.sum()>10
  d=np.c_[np.interp(tt,tt[ok],d[ok,0]),np.interp(tt,tt[ok],d[ok,1])]
  if k==0:cx,wx=d.T
  else:cy,wy=d.T
 b=bs(tt);x=np.linalg.lstsq(b,cx,rcond=None)[0];y=np.linalg.lstsq(b,cy,rcond=None)[0]
 w=lsq_linear(b[:,:5],np.maximum(.01,wx),bounds=(.007,.64)).x
 # ring cross function ranges approximately -0.52..1; allow twist adaptation. Conservative thickness guess.
 d=lsq_linear(b[:,:5],np.maximum(.01,wy)*1.1,bounds=(.007,.64)).x
 return np.clip(np.r_[x,y,w,d,np.zeros(4)],lo+1e-5,hi-1e-5)
def fit(arm,dir,rec,q0):
 cam=np.array(rec['camera_target']);center=np.array(rec['center']);scale=rec['scale'];H=rec['height'];q=q0.copy()
 targets=[];Rs=[]
 for k,v in enumerate(rec['fit']):
  R=np.asarray(v['view_rotation_R']);Rs.append(R)
  if arm=='global_union96':targets.append([support(readm(dir/f'{k:02d}-global.png')>0,d96,R,cam,center,scale,H)])
  elif arm=='visible_local_3x32':
   m=readm(dir/f'{k:02d}-visible-label.png')
   targets.append([support(m==i,d32,R,cam,center,scale,H) for i in (1,2,3)])
  else:
   targets.append([support(readm(dir/f'{k:02d}-amodal-{i}.png')>0,d32,R,cam,center,scale,H) for i in (1,2,3)])
 Y=np.concatenate([x for g in targets for x in g]);assert len(Y)==len(Rs)*96
 log=[];init_sing=None;maxfd=0.;fallback_count=0
 st=time.monotonic()
 for stage in range(4):
  groups=[];fallbacks=[]
  for R in Rs:
   if arm=='global_union96':groups.append([(np.arange(len(sample_t)),d96)])
   elif arm=='amodal_local_oracle_3x32':groups.append(list(zip(bands,[d32]*3)))
   else:
    selected,fallback=observe_candidate_visibility(q,R);groups.append(list(zip(selected,[d32]*3)));fallbacks.extend(fallback)
  fallback_count+=sum(fallbacks);last=[None,None,None,None]
  def rj(p):
   if last[0] is not None and np.array_equal(last[0],p):return last[1],last[2],last[3]
   V,G=samples(p);hh=[];JJ=[]
   for R,vg in zip(Rs,groups):
    for ix,ds in vg:
     D=ds[:,0:1]*R[0]+ds[:,1:2]*R[1];vv=V[ix];Logits=D@vv.T/TEMP;L=logsumexp(Logits,1);weights=np.exp(Logits-L[:,None]);hh.append(L*TEMP)
     gg=(weights@G[ix].reshape(len(ix),78)).reshape(len(ds),3,26);JJ.append((D[:,:,None]*gg).sum(axis=1)/SIG)
   data=(np.concatenate(hh)-Y)/SIG;J=np.concatenate(JJ,0)
   reg=.35*(p-q0)/Pscale;regJ=.35*np.diag(1/Pscale)
   # Twist second-difference weak smoothness prior, same across all arms.
   T=np.array([[1.,-2,1,0],[0,1,-2,1]])
   reg=np.r_[reg,.20*(T@p[22:])];tt=np.zeros((2,26));tt[:,22:]=.20*T
   rr=np.r_[data,reg];jj=np.vstack([J,regJ,tt])
   last[:]=[p.copy(),rr,jj,J];return rr,jj,J
  rf=lambda p:rj(p)[0]
  jf=lambda p:rj(p)[1]
  if stage==0:
   J0=jf(q);Jfd=np.zeros_like(J0)
   for i in range(26):
    v=np.zeros(26);v[i]=1e-6;Jfd[:,i]=(rf(q+v)-rf(q-v))/(2e-6)
   maxfd=float(abs(Jfd-J0).max());assert maxfd<1e-4,maxfd
   init_sing=np.linalg.svd(rj(q)[2],compute_uv=False).tolist()
  n=len(Y)
  def rho(s):
   a=np.sqrt(1+s[:n]/(1.5**2));r=np.empty((3,len(s)))
   r[0,:n]=2*(1.5**2)*(a-1);r[1,:n]=1/a;r[2,:n]=-.5/(1.5**2*a**3);r[0,n:]=s[n:];r[1,n:]=1;r[2,n:]=0;return r
  s=time.monotonic();r=least_squares(rf,q,jac=jf,bounds=(lo,hi),loss=rho,max_nfev=20,ftol=1e-8,gtol=1e-8,xtol=1e-8);q=r.x
  log.append(dict(stage=stage,nfev=r.nfev,njev=r.njev,cost=float(r.cost),seconds=time.monotonic()-s,status=r.status,visible_fallbacks=int(sum(fallbacks)),group_sample_counts=[len(ix) for vg in groups for ix,d in vg]))
  print(dir.name,arm,stage,'cost',round(r.cost,3),'nfev',r.nfev,'sec',round(log[-1]['seconds'],3),flush=True)
 return dict(arm=arm,controls=q.tolist(),initial_controls=q0.tolist(),fit_seconds=time.monotonic()-st,fit_log=log,nfev=sum(x['nfev'] for x in log),jacobian_FD_max_abs=maxfd,initial_singular_values=init_sing,visible_fallbacks=fallback_count,data_scalar_count=len(Y))
if __name__=='__main__':
 # Fit stage reads only listed observation paths, writes controls & receipt. Held not read. 
 out=dict(scope='STRICT mask-only input; evaluation separated',code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256(Path('protocol.json').read_bytes()).hexdigest(),V=len(t),T=len(I),runs=[])
 Path('fit-writer-preflight.json').write_text(json.dumps({"ok":True},allow_nan=False));assert json.load(open('fit-writer-preflight.json'))['ok']
 start=time.monotonic()
 for dir in [Path('observations/side_lock_1'),Path('observations/side_lock_2')]:
  rec=json.load(open(dir/'obs-camera.json'));q=observed_initial(dir,rec)
  for arm in ['global_union96','visible_local_3x32','amodal_local_oracle_3x32']:
   r=fit(arm,dir,rec,q);r['part']=dir.name;r['obs_camera_sha256']=hashlib.sha256((dir/'obs-camera.json').read_bytes()).hexdigest();out['runs'].append(r)
   Path('frozen-mask-only-controls.json').write_text(json.dumps(out,indent=2,allow_nan=False))
 out['fit_total_wall']=time.monotonic()-start;out['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 Path('frozen-mask-only-controls.json').write_text(json.dumps(out,indent=2,allow_nan=False))
 assert len(json.load(open('frozen-mask-only-controls.json'))['runs'])==6
 print('frozen six fits',out['fit_total_wall'],out['peak_rss_kib'],flush=True)
