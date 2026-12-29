import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion,binary_closing,binary_fill_holes,label,distance_transform_edt
D=Path(__file__).resolve().parent.parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from render_views import Camera,raster,join,part_colours
p=argparse.ArgumentParser();p.add_argument('--model',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
m=PosedGLB(a.model);parts=list(m.parts());P,F,owner=join(parts);isnew=any(q.name.startswith('Willow hair v2 |')for q in parts)
oldh={n for node,k,n,prim in m.surfaces()if 85<=node<=117}
hairid=[i for i,q in enumerate(parts)if q.name.startswith('Willow hair v2 |')or q.name in oldh];names=[q.name for q in parts]
headid=names.index('head/0')
palette=part_colours(len(parts));font=lambda n:ImageFont.load_default(size=n)
views=[0,45,90,135,180,225,270,315]
imgs=[];masks=[];rows=[]
for yaw in views:
 cam=Camera([0,1.45,0],.76,yaw,0,size=(360,288));xyz=cam(P)
 hit,w,near=raster(xyz,F,cam.size,np.array([not q.two_sided for q in parts])[owner]);own=owner[np.maximum(hit,0)];hitmask=hit>=0
 hmask=hitmask&np.isin(own,hairid);head=hitmask&(own==headid);hh=np.zeros_like(near)
 yy=P[F[np.maximum(hit,0).ravel()],1];ww=w.reshape(-1,3);Y=(yy*ww).sum(1).reshape(hit.shape)
 scalp=head&(Y>=1.63)
 arr=np.where(hitmask[...,None],palette[own],255).astype('uint8');arr[scalp]=[240,20,30]
 imgs.append(Image.fromarray(arr));out=np.full_like(arr,248);out[hmask]=[77,147,182];out[scalp]=[240,20,30];masks.append(Image.fromarray(out))
 rows.append({'yaw':yaw,'hair_pixels':int(hmask.sum()),'upper_scalp_pixels_y_ge_1p63':int(scalp.sum()),'visible_hair_counts':{names[i]:int((hitmask&(own==i)).sum())for i in hairid}})
board=Image.new('RGB',(4*288,4*382+120),(247,244,238));dr=ImageDraw.Draw(board);dr.text((10,6),'Actual native visible part ownership | red = visible scalp y ≥ 1.63m',font=font(18),fill='#243644')
for r,ims in enumerate([imgs[:4],imgs[4:],masks[:4],masks[4:]]):
 for j,im in enumerate(ims):
  y=32+r*382;dr.text((j*288+8,y),str(views[(r%2)*4+j])+'°',font=font(13),fill='#243644');board.paste(im,(j*288,y+20))
for j,i in enumerate(hairid):
 x=(j%4)*288+4;y=4*382+34+(j//4)*10
 dr.rectangle((x,y,x+10,y+9),fill=tuple(palette[i]));dr.text((x+13,y),names[i].removeprefix('Willow hair v2 | ')[:36],font=font(10),fill='#222222')
board.save(a.out.with_suffix('.jpg'),quality=93);a.out.with_suffix('.json').write_text(json.dumps({'model_sha256':hashlib.sha256(a.model.read_bytes()).hexdigest(),'views':rows},indent=2))
print('visible upper scalp counts',[r['upper_scalp_pixels_y_ge_1p63']for r in rows], 'total',sum(r['upper_scalp_pixels_y_ge_1p63']for r in rows))
