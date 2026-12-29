"""A ordinary independent sweep per member vs B shared flow/segmented polar relative curves.
Inputs are actual observed isolated and visible-ID source masks only. No evaluator path.
"""
from pathlib import Path
import os
import json,hashlib,time,sys,subprocess
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline,PchipInterpolator
from scipy.ndimage import gaussian_filter1d
D=Path(__file__).resolve().parent;T=D/'train';R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from render_views import Camera,raster
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for row in (D/'prereg-precode.sha256').read_text().splitlines():h,p=row.split('  ',1);assert sha(D/p)==h,p
for row in (D/'toolkit-source.sha256').read_text().splitlines():h,p=row.split('  ',1);assert sha(R/p)==h,p
C=json.load(open(T/'packet.json'));assert all(sha(T/p)==h for p,h in C['mask_files'].items());S=C['size'];px=C['metric_pixel_size_m'];center=np.array(C['center_m']);IDs=C['source_group'];yaws=C['train_yaw'];cams={y:Camera(center,C['span_m'],y,0,size=(S,S))for y in yaws};mask={y:{k:np.array(Image.open(T/f'id{k}-iso-{y}.png'))>0 for k in IDs}for y in yaws};srcowner={y:np.array(Image.open(T/f'group-id-{y}.png'))for y in yaws};obs={}
def smooth(v,sigma):return gaussian_filter1d(v,sigma,axis=0,mode='nearest')if sigma else v.copy()
def interp(x,v,q):return np.stack([np.interp(q,x,v[:,i])for i in range(v.shape[1])],axis=-1)
for k in IDs:
 a=[mask[y][k]for y in yaws];r=np.flatnonzero(a[0].any(1)&a[1].any(1));assert np.all(np.diff(r)==1);M=[];B=[]
 for y in r:
  u=[np.flatnonzero(m[y])for m in a];lo=np.array([v.min() for v in u]);hi=np.array([v.max()+1 for v in u]);M.append(center[[0,2]]-(.5*(lo+hi)-S/2)*px);B.append(.5*(hi-lo)*px)
 x=np.array(M);width=np.maximum(smooth(np.array(B),2),px*.5);ref=smooth(x,2);rate=np.sqrt(1+np.sum((np.gradient(ref,r,axis=0)/px)**2,axis=1))+.5;arc=np.r_[0,np.cumsum((rate[1:]+rate[:-1])*.5*np.diff(r))];arc/=arc[-1];stations=np.interp(np.linspace(0,1,30),arc,r);knots=np.interp(np.linspace(0,1,20),arc,r)
 obs[k]={'r':r,'m':x,'width':width,'stations':stations,'knots':knots}
common=np.array(sorted(set.intersection(*[set(v['r'])for v in obs.values()])));assert len(common)==397 and np.all(np.diff(common)==1)
I={k:np.searchsorted(obs[k]['r'],common) for k in IDs};X=np.stack([obs[k]['m'][I[k]]for k in IDs]);rawr=np.linalg.norm(X-X.mean(0),axis=-1);threshold=max(.004,4*px);runs={}
for j,k in enumerate(IDs):
 q=np.flatnonzero(rawr[j]>=threshold);sp=np.split(q,np.flatnonzero(np.diff(q)>1)+1);runs[k]=[r for r in sp if len(r)>=10]
assert {k:[[int(r[0]),int(r[-1])]for r in v]for k,v in runs.items()}=={2:[[0,60],[181,396]],4:[[0,396]],6:[[148,396]],29:[[8,32],[58,396]]}
# Exact orientation: ordered cos,sin ring on +X,+Z; tangent downward. Two center caps same endpoint Y, actual positive shell winding.
F=[]
for j in range(29):
 for i in range(8):a=j*8+i;b=j*8+(i+1)%8;F.extend([[a,b,b+8],[a,b+8,a+8]])
for i in range(8):F.extend([[240,(i+1)%8,i],[241,232+i,232+(i+1)%8]])
F=np.array(F,int);assert F.shape==(480,3)
def direct(k,v):
 r=obs[k]['r'];x=obs[k]['knots'];q=interp(r,v,x);return CubicSpline(x,q,axis=0,bc_type='natural')
def sstep(v):v=np.clip(v,0.,1.);return v*v*(3.-2.*v)
def build_arm(arm,sigma):
 v={k:smooth(obs[k]['m'],sigma)for k in IDs};A={k:direct(k,v[k])for k in IDs};control={'sigma_px':sigma,'ordinary_direct_guide_anchors_per_member':20,'A_shared_section_rings':30};func=A
 if arm=='B':
  Xp=np.stack([v[k][I[k]]for k in IDs]);mean=Xp.mean(0);kn=np.linspace(common[0],common[-1],14);g=CubicSpline(kn,interp(common,mean,kn),axis=0,bc_type='natural');control.update({'shared_center_anchors':14,'cartesian_relative_anchors_per_member':9,'polar_windows':{}});func={}
  for j,k in enumerate(IDs):
   delta=Xp[j]-mean;c0=np.linspace(common[0],common[-1],9);cart=PchipInterpolator(c0,interp(common,delta,c0),axis=0);rr=np.linalg.norm(delta,axis=1);ph=np.arctan2(delta[:,1],delta[:,0]);win=[];data=[]
   for a in runs[k]:
    sl=common[a];R=rr[a];theta=np.unwrap(ph[a]);assert np.all(np.isfinite(theta))and np.all(R>0)
    n=min(7,max(3,int(np.ceil(len(a)/64))+1));x=np.linspace(sl[0],sl[-1],n);rf=PchipInterpolator(x,np.interp(x,sl,R));tf=PchipInterpolator(x,np.interp(x,sl,theta));win.append((sl[0],sl[-1],rf,tf));data.append({'source_window_relative_rows':[int(a[0]),int(a[-1])],'measured_polar_anchors':n,'measured_phase_delta_deg':float(np.degrees(theta[-1]-theta[0]))})
   control['polar_windows'][str(k)]=data
   def f(q, k=k, cart=cart, win=win, direct=A[k], g=g):
    z=np.asarray(q,float);b=direct(z);valid=(z>=common[0])&(z<=common[-1]);jj=np.flatnonzero(valid)
    if not len(jj):return b
    t=z[jj];off=cart(t);base=off.copy()
    for lo,hi,rf,tf in win:
     good=(t>=lo)&(t<=hi);tt=t[good]
     if not len(tt):continue
     a=sstep(np.minimum(tt-lo,hi-tt)/8);r=rf(tt);th=tf(tt);polar=np.c_[r*np.cos(th),r*np.sin(th)];off[good]=(1-a[:,None])*base[good]+a[:,None]*polar
    vv=g(t)+off;w=sstep(np.minimum(t-common[0],common[-1]-t)/12);b[jj]=(1-w[:,None])*b[jj]+w[:,None]*vv;return b
   func[k]=f
 request={}
 for k in IDs:
  s=obs[k]['stations'];x=func[k](s);y=center[1]-(s+.5-S/2)*px;w=interp(obs[k]['r'],obs[k]['width'],s);assert np.all(w>0);request[str(k)]={'centers':np.c_[x[:,0],y,x[:,1]].tolist(),'half':w.tolist()}
 st=time.monotonic();r=subprocess.run(['node',str(D/'rings.mjs')],input=json.dumps(request),text=True,capture_output=True,check=True,timeout=5);elapsed=time.monotonic()-st;out={int(k):np.array(v,float)for k,v in json.loads(r.stdout).items()};assert set(out)==set(IDs)
 for k,p in out.items():
  assert p.shape==(242,3)and np.isfinite(p).all();vol=float(np.einsum('ij,ij->i',p[F[:,0]],np.cross(p[F[:,1]],p[F[:,2]])).sum()/6);assert vol>0,(k,vol);assert np.linalg.norm(np.cross(p[F[:,1]]-p[F[:,0]],p[F[:,2]]-p[F[:,0]]),axis=1).min()>1e-13
 control['actual_brush_ring_seconds']=elapsed;return out,request,control
def iou(a,b):return float((a&b).sum()/max((a|b).sum(),1))
def score(data):
 P=np.vstack([data[k]for k in IDs]);G=np.vstack([F+i*len(data[k])for i,k in enumerate(IDs)]);ow=np.repeat(IDs,len(F));views=[]
 for y in yaws:
  c=cams[y];h,_,_=raster(c(P),G,c.size,False);owner=np.zeros(c.size,int);q=h>=0;owner[q]=ow[h[q]];src=srcowner[y];union=iou(src>0,owner>0);isolated=[];visible=[]
  for k in IDs:
   hh,_,_=raster(c(data[k]),F,c.size,False);isolated.append(iou(mask[y][k],hh>=0));visible.append(iou(src==k,owner==k))
  overlap=(np.sum([mask[y][k]for k in IDs],axis=0)>=2)&(src>0);views.append({'yaw':y,'union_IoU':union,'isolated_IoU':{str(k):v for k,v in zip(IDs,isolated)},'visible_owner_IoU':{str(k):v for k,v in zip(IDs,visible)},'source_overlap_pixels':int(overlap.sum()),'source_overlap_owner_accuracy':float(((owner==src)&overlap).sum()/max(overlap.sum(),1)),'selection_objective':.40*float(np.mean(isolated))+.35*float(np.mean(visible))+.25*union})
 return float(np.mean([v['selection_objective']for v in views])),views
for arm in ['A','B']:
 start=time.monotonic();proposals=[];best=None;best_geo=None;best_request=None
 for sig in [0,1,2,4,6]:
  if time.monotonic()-start>=60:break
  t=time.monotonic();geo,request,c=build_arm(arm,sig);sec=time.monotonic()-t;t=time.monotonic();s,v=score(geo);d=time.monotonic()-t;q={'sigma_px':sig,'objective':s,'views':v,'control_stats':c,'fit_and_geometry_seconds':sec,'raster_score_seconds':d};proposals.append(q);print(arm,sig,round(s,5),[(z['yaw'],round(z['union_IoU'],3),round(z['source_overlap_owner_accuracy'],3))for z in v],flush=True)
  if best is None or s>best['objective']+1e-12:best=q;best_geo=geo;best_request=request
 assert len(proposals)==5
 d=D/'candidate-private';d.mkdir(exist_ok=True);raw={f'P{k}':v for k,v in best_geo.items()};raw['F']=F;np.savez_compressed(d/f'{arm}-geometry.npz',**raw);(d/f'{arm}-controls.json').write_text(json.dumps(best_request,indent=2));(D/f'{arm}-fit.json').write_text(json.dumps({'arm':arm,'genuine_proposals':proposals,'selected':best,'geometry_sha256':sha(d/f'{arm}-geometry.npz'),'controls_sha256':sha(d/f'{arm}-controls.json'),'wall_seconds':time.monotonic()-start,'common_actual_ring_stations_same':True,'source_packet_sha256':sha(T/'packet.json'),'input_policy':'Source-only actual two-view masks and group IDs. No evaluator private geometry.'},indent=2));print(arm,'selected',best['sigma_px'],best['objective'],'wall',time.monotonic()-start,flush=True)
