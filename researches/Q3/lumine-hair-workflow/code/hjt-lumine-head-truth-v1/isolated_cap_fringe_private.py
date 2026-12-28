"""Private approved source-only technical isolation. No source or observation release.
Uses original immutable head NPZ, part7 connected main cap/fringe only; no remesh, no texture or new download.
"""
from pathlib import Path
import hashlib,json,math,time
import numpy as np
from PIL import Image
out=Path(__file__).resolve().parent;root=out/'isolated_cap_fringe_private';root.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
basep=out/'camera-and-source-receipt.json';base=json.load(open(basep))
srcp=out/'private-head-subset-source-PI.npz';src=np.load(srcp)
assert sha(srcp)==base['private_source_geometry']['sha256']
P=src['P'];I=src['I'];N=src['N'];tp=src['triangle_part'];target=src['target'];scale=float(src['scale']);W=640
assert np.array_equal(target,np.array(base['target'])) and scale==base['pixel_scale_px_per_m']
cap=np.flatnonzero(tp==7)
assert len(cap)==1702 and len(np.unique(I[cap]))==1164
def render(ids,yaw,elev):
 a,e=np.radians([yaw,elev]);near=np.cos(e)*np.array([np.sin(a),-np.cos(a),0.])+np.array([0.,0.,np.sin(e)])
 right=np.array([np.cos(a),np.sin(a),0.]);up=np.cross(near,right);R=np.stack([right,up,near]);t=-R@target;s=scale
 p=(P-target)@R.T;q=np.c_[p[:,0]*s+W/2,W/2-p[:,1]*s,p[:,2]]
 light=np.array([-.36,.75,.78])@R;light/=np.linalg.norm(light);basecolor=np.array([200,196,185])
 zbuf=np.full((W,W),-np.inf);tid=np.full((W,W),-1,np.int32);canvas=np.zeros((W,W,3),np.float32)+[41,44,51]
 for k in ids:
  A,B,C=q[I[k]];WPA,WPB,WPC=P[I[k]]
  visible=np.cross(WPB-WPA,WPC-WPA)@near>0
  if not visible:continue
  c=.48+.52*np.clip(N[k]@light,0,1)
  x0=max(0,math.floor(min(A[0],B[0],C[0])));x1=min(W-1,math.ceil(max(A[0],B[0],C[0])))
  y0=max(0,math.floor(min(A[1],B[1],C[1])));y1=min(W-1,math.ceil(max(A[1],B[1],C[1])))
  if x0>x1 or y0>y1:continue
  den=(B[1]-C[1])*(A[0]-C[0])+(C[0]-B[0])*(A[1]-C[1])
  if abs(den)<1e-9:continue
  xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
  u=((B[1]-C[1])*(xx-C[0])+(C[0]-B[0])*(yy-C[1]))/den
  v=((C[1]-A[1])*(xx-C[0])+(A[0]-C[0])*(yy-C[1]))/den;w=1-u-v
  z=u*A[2]+v*B[2]+w*C[2];region=zbuf[y0:y1+1,x0:x1+1]
  hit=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(z>region)
  if not hit.any():continue
  region[hit]=z[hit];tid[y0:y1+1,x0:x1+1][hit]=k
  canvas[y0:y1+1,x0:x1+1][hit]=(u*c[0]+v*c[1]+w*c[2])[hit,None]*basecolor
 mask=np.isfinite(zbuf)
 assert np.array_equal(mask,tid>=0) and np.isin(tid[mask],ids).all()
 return Image.fromarray(canvas.clip(0,255).astype(np.uint8)),zbuf.astype(np.float32),tid,mask,dict(yaw_deg=float(yaw),elevation_deg=float(elev),view_rotation_R=R.tolist(),view_translation_t=t.tolist(),right=right.tolist(),up=up.tolist(),toward_camera=near.tolist(),orthographic_affine_2x3=np.stack([s*right,-s*up]).tolist(),orthographic_offset_px=(np.array([W/2,W/2])-np.stack([s*right,-s*up])@target).tolist())

from scipy.ndimage import label,binary_fill_holes
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MPath
# PREPARATION ONLY: 6 fit, 2 validation, no read/generation of held.
train=[(v['yaw_deg'],v['elevation_deg'])for v in base['groups']['fit_horizontal']['head_hair']]
validation=[(45,-25),(-90,25)]
existing={(r['yaw_deg'],r['elevation_deg']):r for g in ['fit_horizontal','fit_mixed'] for r in base['groups'][g]['head_hair']}
def fileinfo(p):return dict(path=str(p.relative_to(root)),sha256=sha(p),bytes=p.stat().st_size)
def neg_hull(m):
 y,x=np.where(m);xy=np.c_[x,y];hull=ConvexHull(xy);left,right=int(x.min()),int(x.max());top,bottom=int(y.min()),int(y.max())
 X,Y=np.meshgrid(np.arange(left,right+1),np.arange(top,bottom+1));hm=MPath(xy[hull.vertices]).contains_points(np.c_[X.ravel(),Y.ravel()],radius=1e-6).reshape(X.shape)
 return int(np.sum(hm&~m[top:bottom+1,left:right+1])),int(hm.sum())
meta=dict(scope='Private cap/fringe main island actual part7 isolated with all other original geometry hidden; hair cap and bangs not established separate source components. Real scene-visible cap masks from existing view semantic IDs supplied separately as richer occlusion diagnostics. Fit inputs only binary masks/RGB/cameras; no original mesh/texture/shader or hidden depth. No held images read or created during this observation preflight.',source_fbx_sha256=base['source_sha256'],source_geometry_sha256=sha(srcp),original_camera_receipt_sha256=sha(basep),part='local semantic part7 only; original 1702T, 1164 referenced V; exact position graph one connected disk topology',size=[W,W],target=target.tolist(),scale=scale,illumination=base['illumination'],views=dict(fit=[],validation=[]))
start=time.monotonic()
for split,angles in [('fit',train),('validation',validation)]:
 for j,(y,e) in enumerate(angles):
  im,z,tid,m,c=render(cap,y,e);old=existing[(y,e)]
  for f in ['view_rotation_R','view_translation_t','orthographic_affine_2x3','orthographic_offset_px']:assert np.allclose(c[f],old[f],rtol=0,atol=1e-10)
  d=root/split;d.mkdir(exist_ok=True);rgb=d/f'{j:02d}-rgb.png';mp=d/f'{j:02d}-mask.png';vp=d/f'{j:02d}-scene-visible-mask.png'
  im.save(rgb);Image.fromarray(np.uint8(m)*255).save(mp)
  lab=np.load(out/old['files']['visible']['path'])['semantic_part'];vis=lab==7
  assert np.all(~vis|m)
  Image.fromarray(np.uint8(vis)*255).save(vp)
  holes=int((binary_fill_holes(m)&~m).sum());comp=label(m)[1];neg,ha=neg_hull(m)
  xx=dict(prefix=f'{j:02d}',observation_rgb=fileinfo(rgb),observation_mask=fileinfo(mp),scene_visible_mask=fileinfo(vp),isolated_area=int(m.sum()),scene_visible_area=int(vis.sum()),scene_occluded_fraction=float((m&~vis).sum()/m.sum()),mask_components_4conn=int(comp),hole_pixels=holes,convex_hull_missing_pixels=neg,convex_hull_area=ha,convex_hull_negative_fraction=float(neg/ha))
  xx.update(c);meta['views'][split].append(xx);print(split,y,e,'area',xx['isolated_area'],'hidden',round(xx['scene_occluded_fraction'],4),'hull negative',round(xx['convex_hull_negative_fraction'],4),'holes',holes,'components',comp,flush=True)
meta['seconds']=time.monotonic()-start
p=root/'observation-receipt.json';p.write_text(json.dumps(meta,indent=2,allow_nan=False))
print('receipt sha',sha(p),'elapsed',meta['seconds'])
