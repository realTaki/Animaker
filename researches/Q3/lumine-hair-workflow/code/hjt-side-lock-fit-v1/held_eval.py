"""Post-fit-only known mesh metrics. Reads frozen controls and eval-only source. Never feeds evaluation back to solver."""
import numpy as np,json,hashlib,time
from pathlib import Path
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
from fit_masks_only import model,I,raster
data=json.load(open('data-receipt-private.json'));fitfile=Path('frozen-mask-only-controls.json');locked=hashlib.sha256(fitfile.read_bytes()).hexdigest();assert open('BEFORE_HELD_CONTROL_SHA256').read().split()[0]==locked
fits=json.load(open(fitfile));target=np.array(data['camera_target']);scale=data['pixel_scale_px_per_m']
def pick(P,I,seed,n=10000):
 r=np.random.default_rng(seed);tri=P[I];a=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
 xx=r.choice(len(I),n,p=a/a.sum());uv=r.random((n,2));where=uv.sum(1)>1;uv[where]=1-uv[where]
 return tri[xx,0]+uv[:,0:1]*(tri[xx,1]-tri[xx,0])+uv[:,1:2]*(tri[xx,2]-tri[xx,0])
def score(q,ref,gt,Pgt,H,center):
 p=model(np.array(q),False)*H+center
 samp=pick(p,I,4125);true=pick(Pgt,gt,4126)
 v,_=cKDTree(true).query(samp);u,_=cKDTree(samp).query(true)
 cham=float(np.sqrt((np.mean(v*v)+np.mean(u*u))/2)/H)
 ious=[];depth_errors=[];valid=[];frames=[]
 for j,a in enumerate(ref):
  R=np.asarray(a['view_rotation_R']);z=raster(p-target,I,R,w=640,scale=scale)
  gt_mask=a['mask'];gt_depth=a['depth'];mask=np.isfinite(z)
  union=mask|gt_mask;inter=mask&gt_mask
  ious.append(float(inter.sum()/union.sum()));depth_errors.append(float(np.abs(z[inter]-gt_depth[inter]).mean()/H) if inter.any() else None)
  valid.append(int(inter.sum()));frames.append(mask)
 return dict(held_mean_IoU=float(np.mean(ious)),held_IoUs=ious,normalized_sampled_surface_chamfer_RMSE=cham,normalized_source_to_fit_mean_sample_distance=float(np.mean(u)/H),normalized_fit_to_source_mean_sample_distance=float(np.mean(v)/H),held_mean_depth_MAE=float(np.mean([x for x in depth_errors if x is not None])),held_depth_MAE=depth_errors,held_intersection_pixels=valid),frames
def image_pair(p,t):
 # actual mask vs candidate: overlap white, source-only cyan, model extra orange
 a=np.zeros((640,640,3),np.uint8)+[24,27,32];a[p&t]=[238,238,231];a[t&~p]=[62,210,228];a[p&~t]=[237,135,77]
 return a.astype(np.uint8)
results=dict(fit_file_sha256=locked,scope='Known source surface evaluation is post-fit only. No align beyond frame derived from input views. 10k area-weighted samples each, true original triangles and independently authored candidate, normalization H from cardinal silhouette. Held actual visible masks/differential z only, no volume IoU.',runs=[])
for lock,rec in data['locks'].items():
 center=np.asarray(rec['center']);H=rec['height']
 dir=Path('evaluation_only')/lock;orig=np.load(dir/'truth_surface_only.npz');Pgt=orig['P'];gt=orig['I'];ref=[]
 for j,r in enumerate(rec['held']):
  d=np.load(dir/f'{j:02d}-held.npz');ref.append(dict(**r,mask=d['mask'],depth=d['depth']))
 rr=[x for x in fits['runs'] if x['part']==lock]
 initial,frame0=score(rr[0]['initial_controls'],ref,gt,Pgt,H,center)
 print(lock,'init',initial['normalized_sampled_surface_chamfer_RMSE'],initial['held_mean_IoU'],flush=True)
 rows=[('initial from masks',frame0)]
 for r in rr:
  sc,frames=score(r['controls'],ref,gt,Pgt,H,center)
  sc.update(dict(part=lock,arm=r['arm'],fit_seconds=r['fit_seconds'],nfev=r['nfev'],jacobian_fd_max_abs=r['jacobian_FD_max_abs'],visible_fallbacks=r['visible_fallbacks'],initial_singular_min=min(r['initial_singular_values']),source_triangles=len(gt),candidate_triangles=len(I),initial=initial))
  results['runs'].append(sc);rows.append((r['arm'],frames));print(lock,r['arm'],'3D',round(sc['normalized_sampled_surface_chamfer_RMSE'],6),'IoU',round(sc['held_mean_IoU'],5),'depth',round(sc['held_mean_depth_MAE'],5),'nfev',r['nfev'],'fit_sec',round(r['fit_seconds'],3),flush=True)
  # Independently-generated fitted mesh only, not source: private output for inspection.
  p=model(np.array(r['controls']),False)*H+center
  dd=Path('candidate_only');dd.mkdir(exist_ok=True)
  np.savez_compressed(dd/f'{lock}-{r["arm"]}.npz',P=p,I=I,controls=np.array(r['controls']))
 # crops same for all rows per view; source+candidates union fixed crop from observations; not used in metrics
 sel=[0,2,4,6,8];tile=230;left=180
 board=Image.new('RGB',(left+len(sel)*tile,len(rows)*tile+40),(22,25,30));dr=ImageDraw.Draw(board)
 F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
 for j,k in enumerate(sel):
  source=ref[k]['mask'];union=source.copy()
  for lab,m in rows:union|=m[k]
  y,x=np.where(union);cx=(x.max()+x.min())//2;cy=(y.max()+y.min())//2;sz=int(max(x.max()-x.min(),y.max()-y.min())*1.08)+3
  x0=max(0,cx-sz//2);y0=max(0,cy-sz//2);x1=min(640,x0+sz);y1=min(640,y0+sz)
  dr.text((left+j*tile+10,10),f'{ref[k]["yaw_deg"]:+g}° / {ref[k]["elevation_deg"]:+g}°',font=F,fill='white')
  for i,(lab,m) in enumerate(rows):
   yb=i*tile+40;im=Image.fromarray(image_pair(m[k],source)).crop((x0,y0,x1,y1)).resize((tile,tile),Image.Resampling.NEAREST);board.paste(im,(left+j*tile,yb))
   if j==0:dr.text((8,yb+tile//2-8),lab.replace('_',' '),font=F,fill='white')
 board.save(f'{lock}-held-overlay.jpg',quality=93)
results['init_source_frame_method']='frame from fitted mask cardinal views; candidate-only shape params frozen before held evaluation.'
Path('held-result.json').write_text(json.dumps(results,indent=2,allow_nan=False));assert len(json.load(open('held-result.json'))['runs'])==6
print('HELD RECEIPT',hashlib.sha256(open('held-result.json','rb').read()).hexdigest())
