from pathlib import Path
import json,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
from render_views import Camera
src=Path(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json'));ct=json.load(open(src));C={int(f):Camera(x['target_m'],x['picture_height_m'],x['yaw_deg'],x['pitch_deg'],size=(x['pixels'][1],x['pixels'][0]))for f,x in ct['cameras'].items()}
t=np.asarray(next(x for x in json.load(open(D/'run/new-hair-meshes-v5b.json'))if 'flared hook'in x['name'])['railStations'])
name='Willow hair v2 | Cheek curl | viewer-right flared hook/0'
models={n:next(x for x in PosedGLB(D/p).parts()if x.name==name).points for n,p in [('v6b','sleeve/willow-v6b.glb'),('v7b','tip/willow-v7b.glb')]}
traces={}
for n,P in models.items():
 y=P[:len(t)*8].reshape(-1,8,3);z=y[:,2].copy();z[-1]=(y[-1,0]+y[-1,4])/2;traces[n]=np.stack([np.interp(np.linspace(.69,1,81),t,z[:,i])for i in range(3)],axis=-1)
data={n:json.load(open(D/'tip'/f'{n}-occlusion.json'))for n in models}
obs=ct['local_terminal_guide']['observed_polyline_by_frame']
frameorder=[int(f)for f in ct['cameras']]
native={n:Image.open(D/'tip'/f'{n}-film-stock.png').convert('RGB')for n in models}
roles=['Actual source film','V6b actual prior','V7b rejected source-depth test','V7b projected guide / exact visibility']
fnt=lambda n:ImageFont.load_default(size=n)
def image_tile(n,f):
 i=frameorder.index(f);return native[n].crop((i%4*560,i//4*720,i%4*560+560,i//4*720+720))
def annotate(im,f,n,line=True):
 c=C[f];p=c(traces[n])[:,:2];v=next(x for x in data[n]['rows']if x['frame']==f);v0=[x['visible']for x in v['sampleVisibilityDetails']];d=ImageDraw.Draw(im)
 target=np.asarray(obs[str(f)]);d.line([tuple(z)for z in target],fill='#d86613',width=3)
 if line:d.line([tuple(z)for z in p],fill='#153e68',width=3)
 for j,x in enumerate(p):
  col='#0fbebe'if v0[j]else '#f04770'
  d.ellipse((x[0]-1.7,x[1]-1.7,x[0]+1.7,x[1]+1.7),fill=col)
 d.ellipse((p[-1,0]-3,p[-1,1]-3,p[-1,0]+3,p[-1,1]+3),outline='yellow',width=2)
 return im
frames=[239,299,319,329];w,h=370,220
board=Image.new('RGB',(4*w,83+len(roles)*(h+27)),(247,244,238));d=ImageDraw.Draw(board)
d.text((10,6),'Willow | source-visible hook arc vs actual native visibility',font=fnt(24),fill='#233648')
d.text((10,39),'Same real film cameras. Rejected local geometry test; source reprojection improves, but named outer-S sheet obstructs the visible arc.',font=fnt(14),fill='#233648')
for j,f in enumerate(frames):
 c=C[f];v=next(x for x in data['v7b']['rows']if x['frame']==f)
 d.text((j*w+8,61),f'f{f} {c.yaw:.1f}° | '+('held-by-fit'if f in ct['held_tip_curve_and_mark_frames']else'fit'),font=fnt(13),fill='#233648')
 p=np.vstack([np.array(obs[str(f)]),c(traces['v6b'])[:,:2],c(traces['v7b'])[:,:2]])
 # Include actual face/near ear adjacent source point when visible, same crop for all rows.
 broad=ct['points']['temple_front_blade_tip']['actual_reprojection']if 'actual_reprojection'in ct['points']['temple_front_blade_tip'] else None
 x0=max(0,int(p[:,0].min())-85);x1=min(560,int(p[:,0].max())+18);y0=289;y1=430
 raw=Image.open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_TIP_WORK}/')+f'f{f}.png').convert('RGB')
 ims=[raw,image_tile('v6b',f),image_tile('v7b',f),annotate(image_tile('v7b',f),f,'v7b')]
 for i,im in enumerate(ims):
  crop=im.crop((x0,y0,x1,y1));crop.thumbnail((w,h),Image.Resampling.LANCZOS)
  # Same camera crop gets identical scaling for every row of that column.
  if crop.width<min(w,x1-x0)*1.3:
   sc=min(w/crop.width,h/crop.height);crop=crop.resize((round(crop.width*sc),round(crop.height*sc)),Image.Resampling.LANCZOS)
  y=83+i*(h+27);board.paste(crop,(j*w+(w-crop.width)//2,y+27))
  if i==3:d.text((j*w+6,y+3),f'guide visible {v["trace_actual_visible_samples"]}/81 | tip error {v["tip_error_px"]:.1f}px',font=fnt(12),fill='#233648')
for i,r in enumerate(roles):
 if i<3:d.text((10,83+i*(h+27)+4),r,font=fnt(15),fill='#233648')
board.save(D/'tip/v7b-user-film-comparison.jpg',quality=94,subsampling=0)
# Fixed role camera actual old/new head shape, source head crop and whole role same layout.
orig=Image.open(D/'sleeve/v6b-stock.png');new=Image.open(D/'tip/v7b-stock.png');w,h=280,430;g=Image.new('RGB',(4*w,74+3*(h+27)),(247,244,238));d=ImageDraw.Draw(g);d.text((10,6),'Willow | unadmitted local source-tip observation',font=fnt(24),fill='#233648');d.text((10,38),'Fixed nominal actual source head illustration and same native pose; V6b remains the carrier.',font=fnt(14),fill='#233648')
for j,yaw in enumerate([0,315,270,180]):
 d.text((j*w+8,57),str(yaw)+'°',font=fnt(12),fill='#233648')
 for i,im in enumerate([Image.open(D/'source'/f'registered-head-{yaw:03}.png'),orig.crop((j*w,h,(j+1)*w,2*h)),new.crop((j*w,h,(j+1)*w,2*h))]):
  if im.size!=(w,h):im=im.resize((w,h))
  g.paste(im,(j*w,74+i*(h+27)+27))
for i,r in enumerate(['Actual nominal primary head illustration','V6b current retained baseline','V7b source geometric diagnostic (rejected)']):d.text((10,74+i*(h+27)+4),r,font=fnt(15),fill='#233648')
g.save(D/'tip/v7b-fixed-head-comparison.jpg',quality=93,subsampling=0)
