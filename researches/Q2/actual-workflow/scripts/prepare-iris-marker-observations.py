"""One PRIVATE oracle marker image observation generation, separate from fit.

Synthetic point fiducials placed on actual visible source iris surface from
the predeclared 3x3 front-mask grid. True source depth and per-pixel triangle
IDs only here to simulate physically visible labeled 2D point observations;
no XYZ, depth or triangle identity leaves this renderer. No true source
vertices exported, no changes to source art, no held camera rendered/used.
"""
from pathlib import Path
import os
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
R=Path(os.environ['ANIMAKER_Q2_TRUTH'])/'isolated_iris60_private';Out=R/'oracle_markers_training_only';Out.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rp=R/'camera-receipt.json';r=json.loads(rp.read_text());assert sha(rp)=='303f8d56db05e5a2388a2fd24885ceacd40c3852e642e65265976d452e5c7b59'
s=float(r['pixel_scale_px_per_world']);E=[0,-90,-45,45,90];meta={int(q['yaw_deg']):q for q in r['views']['fit']};assert not set((a,0)for a in E)&set((q['yaw_deg'],q['elevation_deg'])for q in r['views']['held_evaluation_only'])
colors=[(242,62,72),(59,193,88),(43,119,238),(242,173,40),(196,75,224),(46,221,223),(232,114,181),(245,244,90),(235,235,235)]
out={}
for label in ['world_x_negative','world_x_positive']:
 images={};data={};masks={}
 for a in E:
  q=meta[a]['instances'][label];f=q['observation_mask'];d=q['evaluation_only_depth_id'];g=q['observation_rgb']
  assert all(sha(R/v['path'])==v['sha256']for v in [f,d,g])
  masks[a]=np.array(Image.open(R/f['path']).convert('L'))>127;dd=np.load(R/d['path'])
  data[a]=(np.asarray(dd['depth'],float)*s,np.asarray(dd['triangle_id']))
  assert np.array_equal(np.isfinite(data[a][0]),masks[a])and np.array_equal(data[a][1]>=0,masks[a])
  images[a]=Image.open(R/g['path']).convert('RGB')
 front=masks[0];y,x=np.nonzero(front);inner=nd.binary_erosion(front,iterations=2);ii,jj=np.nonzero(inner);possible=np.c_[jj+.5,ii+.5]
 points=[]
 for i,qy in enumerate([.25,.5,.75]):
  for j,qx in enumerate([.25,.5,.75]):
   target=np.array([x.min()+qx*(x.max()-x.min()+1),y.min()+qy*(y.max()-y.min()+1)])
   ds=np.linalg.norm(possible-target,axis=1);k=int(np.argmin(ds))
   if ds[k]>3.:continue
   u,v=possible[k];kx,ky=int(np.floor(u)),int(np.floor(v));dep=data[0][0][ky,kx];tri=int(data[0][1][ky,kx])
   assert np.isfinite(dep) and tri>=0
   # The source ray center and true depth refer to a surface point. Kept
   # only in private renderer memory, not serialized in the observation.
   points.append((i*3+j,u,v,dep,tri))
 out[label]={'markers':[],'visibleCounts':{},'renderedImages':{}}
 for k,u,v,z,tr in points:
  marker={'id':int(k),'source2DPixelCenter':[float(u),float(v)],'observations':{}}
  for a in E:
   t=np.deg2rad(a);X=u-320;Y=v-320
   q=np.array([320+X*np.cos(t)-z*np.sin(t),320+Y]);Z=X*np.sin(t)+z*np.cos(t)
   x,y=np.floor(q).astype(int);m=data[a][0];tid=data[a][1]
   # Strict source-face category identity plus depth tolerance at the
   # actual projected raster pixel. If not observed, do not fabricate.
   visible=0<=x<640 and 0<=y<640 and tid[y,x]==tr and np.isfinite(m[y,x])and abs(m[y,x]-Z)<=1.
   if not visible:marker['observations'][str(a)]=None;continue
   marker['observations'][str(a)]=[float(x)+.5,float(y)+.5]
   # Actual training evidence image: label fiducial at its visible
   # physically projected pixel. Tiny cross for visual inspection only;
   # machine consumes quantized center (not depth or tri ID).
   dr=ImageDraw.Draw(images[a]);col=colors[k]
   dr.point((int(x),int(y)),fill=col)
  out[label]['markers'].append(marker)
 for a in E:
  count=sum(q['observations'][str(a)]is not None for q in out[label]['markers']);out[label]['visibleCounts'][str(a)]=count
  f=Out/f'{label}-yaw{a:+d}-markers.png';images[a].save(f);out[label]['renderedImages'][str(a)]={'path':f.name,'sha256':sha(f)}
obs={'scope':'PRIVATE oracle-assisted synthetic marker observation generation on exact isolated iris base original surface. Fit file contains only visible quantized 2D marker identities and image hashes; no 3D source point/depth/triangle ID. True source depth used in this separate renderer solely to place fiducials and test visibility, no held views touched. This is not RGB matching nor attainable from arbitrary generated videos by default.',
 'sourceIsolationReceiptSHA':sha(rp),'trainingAngles':E,'markerSelectionRule':'front mask normalized grid .25/.5/.75 each axis; nearest 2px-eroded interior pixel within3px','targetVisibilityRule':'actual source triangle same at target pixel and true source*scale ray depth mismatch<=1px; absent unknown','instances':out}
p=Out/'observations.json';p.write_text(json.dumps(obs,indent=2,allow_nan=False));print(p,sha(p));print([(k,v['visibleCounts'])for k,v in out.items()])
