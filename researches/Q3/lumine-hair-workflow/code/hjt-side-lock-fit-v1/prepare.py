import json, numpy as np,hashlib,math,time
from pathlib import Path
from PIL import Image,ImageDraw
source_dir=Path(__import__('os').environ['ANIMAKER_LUMINE_TRUTH']).resolve()
code=(source_dir/'render_hjt_head.py').read_text().split("contact('actual-isolation.jpg'",1)[0]
# no other source renderer output regenerated; preserve exact target/scale
exec(code)
# prefix sets out based on this script location
base=json.load(open(source_dir/'camera-and-source-receipt.json'))
assert np.allclose(target,base['target']) and abs(scale-base['pixel_scale_px_per_m'])<1e-7
prot=json.load(open('protocol.json'))
cuts=[.375,.6875]
def polys(p,yaw,elev):
 # exact source triangles z-buffer only, part classification later from raster fragments
 a,e=np.radians([yaw,elev]);r=np.array([np.cos(a),np.sin(a),0.]);near=np.array([np.sin(a)*np.cos(e),-np.cos(a)*np.cos(e),np.sin(e)]);up=np.cross(near,r);R=np.stack([r,up,near]);q0=(p.P-target)@R.T
 proj=np.c_[q0[:,0]*scale+320,320-q0[:,1]*scale,q0[:,2]]
 Ts=proj[p.I];orig=p.P[p.I];fn=np.cross(orig[:,1]-orig[:,0],orig[:,2]-orig[:,0]);visible=fn@near>0.
 return R,Ts,orig,visible
def world_row(mask,R,axis):
 yy,xx=np.where(mask);r,u,_=R;return target[axis]+(xx+.5-320)*r[axis]/scale+(320-yy-.5)*u[axis]/scale
def frame_from_obs(obs):
 ranges=[[],[],[]]
 for key,axis in [(0,0),(5,0),(2,1),(4,1)]:
  m,R=obs[key];ranges[axis].extend(world_row(m,R,axis).tolist());ranges[2].extend(world_row(m,R,2).tolist())
 lo=np.array([min(x) for x in ranges]);hi=np.array([max(x) for x in ranges]);return (lo+hi)/2,float(hi[2]-lo[2])
def fragment_labels(p,yaw,elev,center,sz):
 R,Ts,orig,visible=polys(p,yaw,elev);Z=np.full((640,640),-np.inf);label=np.zeros((640,640),np.uint8);bands=np.zeros((3,640,640),bool)
 for k,(A,B,C) in enumerate(Ts):
  if not visible[k]:continue
  x0=max(0,int(math.floor(min(A[0],B[0],C[0]))));x1=min(639,int(math.ceil(max(A[0],B[0],C[0]))));y0=max(0,int(math.floor(min(A[1],B[1],C[1]))));y1=min(639,int(math.ceil(max(A[1],B[1],C[1]))))
  if x0>x1 or y0>y1:continue
  den=(B[1]-C[1])*(A[0]-C[0])+(C[0]-B[0])*(A[1]-C[1])
  if abs(den)<1e-9:continue
  xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
  u=((B[1]-C[1])*(xx-C[0])+(C[0]-B[0])*(yy-C[1]))/den;v=((C[1]-A[1])*(xx-C[0])+(A[0]-C[0])*(yy-C[1]))/den;w=1-u-v
  good=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)
  if not np.any(good):continue
  d=u*A[2]+v*B[2]+w*C[2]
  z=u*orig[k,0,2]+v*orig[k,1,2]+w*orig[k,2,2]
  t=.5-(z-center[2])/sz
  c=np.digitize(t,cuts)+1
  for j in range(3):bands[j,y0:y1+1,x0:x1+1]|=good&(c==j+1)
  zl=Z[y0:y1+1,x0:x1+1];hit=good&(d>zl);zl[hit]=d[hit];label[y0:y1+1,x0:x1+1][hit]=c[hit]
 return Z,label,bands
receipt=dict(scope=prot['private_scope'],source_fbx_sha=base['source_sha256'],source_receipt_sha=sha(source_dir/'camera-and-source-receipt.json'),camera_target=target.tolist(),pixel_scale_px_per_m=scale,width=640,height=640,locks={})
for j,key in [(7,'side_lock_1'),(8,'side_lock_2')]:
 p=parts[j];fit=out/'observations'/key;fit.mkdir(parents=True,exist_ok=True);ev=out/'evaluation_only'/key;ev.mkdir(parents=True,exist_ok=True)
 prep=[]
 for a,e in prot['fit_views']:
  im,z,tid,lab,c=render([j],a,e);m=np.isfinite(z);prep.append((m,np.asarray(c['view_rotation_R'])))
 center,H=frame_from_obs(prep);print(key,'frame derived ONLY masks',center,H,flush=True)
 rec=dict(center=center.tolist(),height=H,center_definition='fit mask occupied pixel centers at cardinal orthographic views, no source mesh bounds',fit=[],held=[])
 for k,(a,e) in enumerate(prot['fit_views']):
  im,z,tid,lab,c=render([j],a,e);zz,labels,bands=fragment_labels(p,a,e,center,H)
  m=np.isfinite(z);assert np.array_equal(m,labels>0) and np.array_equal(m,bands.any(0)) and np.array_equal(z,zz.astype(np.float32))
  pre=f'{k:02d}';im.save(fit/f'{pre}-rgb.png');Image.fromarray(np.uint8(m)*255).save(fit/f'{pre}-global.png');Image.fromarray(labels).save(fit/f'{pre}-visible-label.png')
  for i,b in enumerate(bands):Image.fromarray(np.uint8(b)*255).save(fit/f'{pre}-amodal-{i+1}.png')
  c.update(dict(prefix=pre,mask_area=int(m.sum()),visible_area=[int((labels==i).sum()) for i in (1,2,3)],amodal_area=[int(b.sum()) for b in bands],amodal_overlap_fraction=float((bands.sum(0)>1).sum()/m.sum())))
  rec['fit'].append(c)
 # Source geometry and held mask/depth only to separate eval directory, never input to fit.
 np.savez_compressed(ev/'truth_surface_only.npz',P=p.P,I=p.I)
 for k,(a,e) in enumerate(prot['held_views']):
  im,z,_,_,c=render([j],a,e);im.save(ev/f'{k:02d}-rgb.png');np.savez_compressed(ev/f'{k:02d}-held.npz',depth=z,mask=np.isfinite(z));c['prefix']=f'{k:02d}';rec['held'].append(c)
 receipt['locks'][key]=rec
 # observations: only fit mask/camera info, not even held camera poses or geometry
 obsrec={k:v for k,v in rec.items() if k!='held'};obsrec.update(dict(camera_target=target.tolist(),scale=scale,source_sample_receipt=receipt['source_receipt_sha'],cuts=cuts))
 (fit/'obs-camera.json').write_text(json.dumps(obsrec,indent=2,allow_nan=False))
 print(key,'actual observed band overlap avg',np.mean([x['amodal_overlap_fraction'] for x in rec['fit']]),'clipcheck', [x['visible_area'] for x in rec['fit']],flush=True)
(out/'data-receipt-private.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))
# Source geometry never copied outside this user's private study; derive camera projection observations as authorized.
print('done')
