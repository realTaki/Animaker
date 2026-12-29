from pathlib import Path
import os
import sys,json,time,hashlib
import numpy as np
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from render_views import Camera,raster
from strict_crossing_gate import cross_exact
from surface_metrics import dist_vec
D=Path(__file__).resolve().parent;T=D/'train';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for l in (D/'prereg.sha256').read_text().splitlines():h,p=l.split('  ',1);assert sha(D/p)==h
q=json.load(open(T/'packet.json'));assert all(sha(T/p)==h for p,h in q['observation_file_sha256'].items());cfg=q['camera'];S=cfg['size'];z=np.load(T/'scaffold.npz');base=z['centers'];rays=z['rays'];width={k:z[k]for k in 'AB'};car=np.load(T/'fixed-carrier.npz');assert sha(T/'fixed-carrier.npz')==json.load(open(D/'carrier-receipt.json'))['carrier_sha256'];fixed={k:(car[f'{k}_P'],car[f'{k}_F'])for k in ['fixed76','skin_brow','other']};assert len(fixed['fixed76'][1])==132
views=[]
for yaw in [180,135,90,112.5]:
 v=np.load(T/f'view-{yaw}.npz');views.append((Camera(cfg['center_m'],cfg['span_m'],yaw,0,size=(S,S)),{p:v[p]for p in v.files}))
F=[]
for j in range(7):
 for k in range(8):
  a=j*8+k;b=j*8+(k+1)%8;c=(j+1)*8+k;d=(j+1)*8+(k+1)%8;F.extend([[a,b,c],[b,d,c]])
for k in range(8):F.extend([[64,(k+1)%8,k],[65,56+k,56+(k+1)%8]])
F=np.array(F,int);assert len(F)==128
tt=np.linspace(0,1,8);mid=np.exp(-((tt-.48)/.24)**2)*np.sin(np.pi*tt);low=np.clip((tt-.42)/.58,0,1)**2;cut=base[:,1].min()+.4*np.ptp(base[:,1]);tri76=fixed['fixed76'][0][fixed['fixed76'][1]]
def geom(x,arm):
 c=base.copy();p=x;c[:,[0,2]]+=low[:,None]*p[:2]*.001+mid[:,None]*p[2:4]*.001
 scale=1+low[:,None]*p[4:6]+mid[:,None]*p[6:8]
 xz=c[:,None,[0,2]]+rays[None,:,:]*width[arm][:,:,None]*scale[:,None,:]
 v=np.stack([xz[:,:,0],np.broadcast_to(c[:,1,None],xz.shape[:2]),xz[:,:,1]],-1).reshape(-1,3);return np.vstack([v,c[[0,-1]]])
def iou(a,b):
 de=(a|b).sum();return float((a&b).sum()/de) if de else 1.
def score(x,arm):
 p=geom(x,arm);tri=p[F];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5;pen=.01*np.mean(np.r_[x[:4]/4,x[4:]/.2]**2)
 if min(area)<1e-12 or max(abs(x[:4]))>4.000001 or max(abs(x[4:]))>.200001:pen+=1
 # True fixed oracle neighbor and distal known carrier, common physical constraints. Candidate source target geometry not used.
 dst=tri[:,:,1].mean(1)<=cut
 counts={}
 for k,(v,f) in fixed.items():
  counts[k]=len(cross_exact(p,F,v,f,selected_a=dst if k=='other' else None))
 query=np.vstack([p[p[:,1]<=cut],tri[dst].mean(1)]);near=np.array([np.sqrt(dist_vec(y,tri76).min())for y in query]);gap=float(np.mean(near<.00015));pen+=.02*min(counts['fixed76'],50)+.03*min(counts['skin_brow'],50)+.002*min(counts['other'],100)+.005*gap
 iso=[];own=[];rows=[]
 for c,v in views:
  h,_,dep=raster(c(p),F,c.size,False);m=h>=0;owner=(dep>v['fixed_depth']+1e-5)&v['known_owner'];i=iou(m,v['isolated78']);j=iou(owner,v['source_owner']==78);iso.append(i);own.append(j)
  rows.append({'yaw':c.yaw,'iso':i,'visible_owner':j})
 a,b=float(np.mean(iso)),float(np.mean(own));shape=.65*a+.35*b
 if a<.80 or min(iso)<.65:pen+=1.
 return shape-pen,{'shape':shape,'iso':a,'owner':b,'known_carrier_exact_contacts':counts,'fixed76_distal_near_gap_fraction':gap,'min_fixed76_distal_sample_gap_mm':float(near.min()*1000),'min_area_mm2':float(min(area)*1e6),'rows':rows,'penalty':float(pen)}
(D/'candidate-private').mkdir(exist_ok=True)
for k in 'AB':
 t=time.monotonic();x=np.zeros(8);s,r=score(x,k);log=[{'objective':s,'metrics':r}]
 for scale in [1,.5,.25,.125]:
  for j in range(8):
   step=scale*(2 if j<4 else .10);cand=[]
   for dt in [-step,step]:
    a=x.copy();a[j]+=dt;ss,rr=score(a,k);cand.append((ss,a,rr));log.append({'objective':ss,'metrics':rr,'index':j,'delta':dt})
   b=max(cand,key=lambda p:p[0])
   if b[0]>s+1e-12:s,x,r=b
 assert len(log)==65
 p=geom(x,k);np.savez_compressed(D/f'candidate-private/{k}.npz',P78=p,F=F,controls=x);res={'arm':k,'evaluations':len(log),'initial':log[0],'selected':{'objective':s,'metrics':r},'wall_seconds':time.monotonic()-t,'candidate_sha256':sha(D/f'candidate-private/{k}.npz'),'proposal_receipts':log};(D/f'{k}-fit.json').write_text(json.dumps(res,indent=2));print(k,res['selected'],res['wall_seconds'],flush=True)
