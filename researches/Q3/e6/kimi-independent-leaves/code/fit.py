from pathlib import Path
import os
import sys,json,hashlib,time
import numpy as np
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from render_views import Camera,raster
D=Path(__file__).resolve().parent;T=D/'train';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for l in (D/'prereg.sha256').read_text().splitlines():h,p=l.split('  ',1);assert sha(D/p)==h
q=json.load(open(T/'packet.json'));assert all(sha(T/p)==h for p,h in q['observation_file_sha256'].items());cfg=q['camera'];S=cfg['size'];ids=q['ids'];z=np.load(T/'scaffold.npz');rays=z['rays'];base={i:(z[f'centers{i}'],z[f'radii{i}'])for i in ids}
views=[]
for yaw in [180,135,90]:
 v=np.load(T/f'view-{yaw}.npz');views.append((Camera(cfg['center_m'],cfg['span_m'],yaw,0,size=(S,S)),{p:v[p]for p in v.files}))
F=[]
for j in range(7):
 for k in range(8):
  a=j*8+k;b=j*8+(k+1)%8;c=(j+1)*8+k;d=(j+1)*8+(k+1)%8;F.extend([[a,b,c],[b,d,c]])
for k in range(8):F.extend([[64,(k+1)%8,k],[65,56+k,56+(k+1)%8]])
F=np.array(F,int);assert len(F)==128
tt=np.linspace(0,1,8);mid=np.exp(-((tt-.48)/.24)**2)*np.sin(np.pi*tt);low=np.clip((tt-.42)/.58,0,1)**2
def geom(x):
 out={}
 for j,i in enumerate(ids):
  c,w=base[i];p=x.reshape(2,8)[j];cc=c.copy();cc[:,[0,2]]+=low[:,None]*p[:2]*.001+mid[:,None]*p[2:4]*.001
  scales=1+low[:,None]*p[4:6]+mid[:,None]*p[6:8]
  xz=cc[:,None,[0,2]]+rays[None,:,:]*w[:,:,None]*scales[:,None,:]
  V=np.stack([xz[:,:,0],np.broadcast_to(cc[:,1,None],xz.shape[:2]),xz[:,:,1]],-1).reshape(-1,3);V=np.vstack([V,cc[[0,-1]]]);out[i]=V
 return out
def iou(a,b):
 d=(a|b).sum();return float((a&b).sum()/d) if d else 1.
def score(x,arm):
 g=geom(x);xx=x.reshape(2,8);pen=.01*np.mean(np.c_[xx[:,:4]/4,xx[:,4:]/.2]**2);areas=[]
 for p in g.values():
  t=p[F];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5;areas+=a.tolist()
 if max(abs(xx[:,:4]).ravel())>4.00001 or max(abs(xx[:,4:]).ravel())>.200001 or min(areas)<1e-12:pen+=1.
 isoS=[];ownerS=[];browS=[];rows=[]
 for c,v in views:
  Ds=[];iso=[]
  for i in ids:
   h,_,dd=raster(c(g[i]),F,c.size,False);m=h>=0;Ds.append(dd);iso.append(iou(m,v[f'isolated{i}']))
  d=np.max(Ds,axis=0);owner=np.where((d>v['fixed_depth']+1e-5)&v['known_owner'],np.asarray(ids)[np.argmax(Ds,axis=0)],0)
  own=[iou(owner==i,v['source_owner']==i)for i in ids];pot=v['potential_brow'];truth=v['source_visible_brow'];neg=pot&~truth;pred=pot&~(d>v['brow_depth']+1e-5)
  classes=[float((pred&truth).sum()/truth.sum())]if truth.any()else []
  if neg.any():classes.append(float((~pred&neg).sum()/neg.sum()))
  br=None if not classes else float(np.mean(classes))
  isoS+=iso;ownerS+=own
  if br is not None:browS.append(br)
  rows.append({'yaw':c.yaw,'iso':iso,'owner':own,'eligible_brow':br,'visible_brow_px':int(pred.sum())})
 a,b,c=map(lambda v:float(np.mean(v)),[isoS,ownerS,browS]);s=(a if arm=='A'else .55*a+.25*b+.20*c)-pen
 return s,{'iso':a,'visible_owner':b,'eligible_brow':c,'training_rows':rows,'penalty':float(pen),'min_area_mm2':min(areas)*1e6}
(D/'candidate-private').mkdir(exist_ok=True)
for arm in 'AB':
 tm=time.monotonic();x=np.zeros(16);s,metrics=score(x,arm);log=[{'objective':s,'metrics':metrics}]
 for factor in [1.,.5]:
  for j in range(len(x)):
   step=factor*(2 if j%8<4 else .1);v=[]
   for dt in [-step,step]:
    t=x.copy();t[j]+=dt;sc,me=score(t,arm);v.append((sc,t,me));log.append({'objective':sc,'metrics':me,'index':j,'delta':dt})
   best=max(v,key=lambda z:z[0])
   if best[0]>s+1e-12:s,x,metrics=best
 assert len(log)==65
 g=geom(x);np.savez_compressed(D/f'candidate-private/{arm}.npz',**{f'P{i}':p for i,p in g.items()},F=F,controls=x);r={'arm':arm,'evaluations':len(log),'initial':log[0],'selected':{'objective':s,'metrics':metrics},'wall_seconds':time.monotonic()-tm,'candidate_sha256':sha(D/f'candidate-private/{arm}.npz'),'proposal_receipts':log};(D/f'{arm}-fit.json').write_text(json.dumps(r,indent=2));print(arm,r['selected'],r['wall_seconds'],flush=True)
