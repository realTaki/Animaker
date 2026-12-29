from pathlib import Path
import json,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
from render_views import Camera
ct=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json')));C={int(f):Camera(x['target_m'],x['picture_height_m'],x['yaw_deg'],x['pitch_deg'],size=(x['pixels'][1],x['pixels'][0]))for f,x in ct['cameras'].items()}
t=np.asarray(next(x for x in json.load(open(D/'run/new-hair-meshes-v5b.json'))if 'flared hook'in x['name'])['railStations'])
name='Willow hair v2 | Cheek curl | viewer-right flared hook/0'
files={'V6b':'sleeve/willow-v6b.glb','V7b':'tip/willow-v7b.glb','V8':'outer-order/willow-v8.glb'}
traces={}
for n,p in files.items():
 P=next(x for x in PosedGLB(D/p).parts()if x.name==name).points;y=P[:len(t)*8].reshape(-1,8,3);z=y[:,2].copy();z[-1]=(y[-1,0]+y[-1,4])/2;traces[n]=np.stack([np.interp(np.linspace(.69,1,81),t,z[:,i])for i in range(3)],axis=-1)
data={'V6b':json.load(open(D/'tip/v6b-occlusion.json')),'V7b':json.load(open(D/'tip/v7b-occlusion.json')),'V8':json.load(open(D/'outer-order/v8-all7.json'))}
obs=ct['local_terminal_guide']['observed_polyline_by_frame'];frameorder=[int(f)for f in ct['cameras']]
native={n:Image.open(D/p).convert('RGB')for n,p in [('V6b','tip/v6b-film-stock.png'),('V7b','tip/v7b-film-stock.png'),('V8','outer-order/v8-film-stock.png')]}
def image_tile(n,f):
 i=frameorder.index(f);return native[n].crop((i%4*560,i//4*720,i%4*560+560,i//4*720+720))
fnt=lambda n:ImageFont.load_default(size=n)
def annotate(im,f,n):
 c=C[f];p=c(traces[n])[:,:2];v=next(x for x in data[n]['rows']if x['frame']==f);visible=[x['visible']for x in v['sampleVisibilityDetails']];d=ImageDraw.Draw(im);target=np.asarray(obs[str(f)]);d.line([tuple(z)for z in target],fill='#d86613',width=3);d.line([tuple(z)for z in p],fill='#153e68',width=3)
 for j,a in enumerate(p):
  col='#0fbebe'if visible[j]else'#f04770';d.ellipse((a[0]-1.7,a[1]-1.7,a[0]+1.7,a[1]+1.7),fill=col)
 d.ellipse((p[-1,0]-3,p[-1,1]-3,p[-1,0]+3,p[-1,1]+3),outline='yellow',width=2);return im
frames=[239,299,319,329];w,h=360,210
roles=['Actual source film','V6b prior','V7b source projection alone (rejected)','V8 source projection + local layer order','V8 exact guide ray visibility']
board=Image.new('RGB',(4*w,82+len(roles)*(h+24)),(247,244,238));d=ImageDraw.Draw(board);d.text((10,6),'Willow | actual source placement and layer order',font=fnt(24),fill='#233648');d.text((10,39),'Same real film source and native cameras. Cyan = actual visible guide; red = remaining own-surface/uncertain guide. No whole art acceptance.',font=fnt(14),fill='#233648')
for j,f in enumerate(frames):
 c=C[f];q=np.array(obs[str(f)]);p=np.concatenate([q,c(traces['V6b'])[:,:2],c(traces['V7b'])[:,:2]],axis=0);x0=max(0,int(p[:,0].min())-85);x1=min(560,int(p[:,0].max())+18);y0=289;y1=430
 a=next(x for x in data['V7b']['rows']if x['frame']==f);b=next(x for x in data['V8']['rows']if x['frame']==f)
 d.text((j*w+8,59),f'f{f} {c.yaw:.1f}° | '+('held-by-fit'if f in ct['held_tip_curve_and_mark_frames']else'fit'),font=fnt(13),fill='#233648')
 raw=Image.open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_TIP_WORK}/')+f'f{f}.png').convert('RGB')
 ims=[raw,image_tile('V6b',f),image_tile('V7b',f),image_tile('V8',f),annotate(image_tile('V8',f),f,'V8')]
 for i,im in enumerate(ims):
  crop=im.crop((x0,y0,x1,y1));sc=min(w/crop.width,h/crop.height);crop=crop.resize((round(crop.width*sc),round(crop.height*sc)),Image.Resampling.LANCZOS)
  y=82+i*(h+24);board.paste(crop,(j*w+(w-crop.width)//2,y+24))
  if i==4:d.text((j*w+5,y+3),f'visible {a["trace_actual_visible_samples"]} to {b["trace_actual_visible_samples"]}/81 | tip {b["tip_error_px"]:.1f}px',font=fnt(12),fill='#233648')
for i,r in enumerate(roles):
 if i<4:d.text((10,82+i*(h+24)+4),r,font=fnt(15),fill='#233648')
board.save(D/'outer-order/v8-user-film-comparison.jpg',quality=94,subsampling=0)
w,h=280,430;n0=Image.open(D/'sleeve/v6b-stock.png');n1=Image.open(D/'tip/v7b-stock.png');n2=Image.open(D/'outer-order/v8-stock.png')
def fourboard(kind,rows):
 ims=[];g=Image.new('RGB',(4*w,77+len(rows)*(h+27)),(247,244,238));d=ImageDraw.Draw(g);d.text((10,6),'Willow | measured local order correction',font=fnt(24),fill='#233648');d.text((10,38),'Same fixed nominal role reference and actual native stock. Scoped candidate; unresolved whole hair/body/cloth form.',font=fnt(14),fill='#233648')
 for j,yaw in enumerate([0,315,270,180]):
  d.text((j*w+8,57),str(yaw)+'°',font=fnt(12),fill='#233648')
  for i,(label,im,row) in enumerate(rows):
   q=Image.open(D/'source'/f'registered-{kind}-{yaw:03}.png')if im is None else im.crop((j*w,row*h,(j+1)*w,(row+1)*h))
   if q.size!=(w,h):q=q.resize((w,h))
   g.paste(q,(j*w,77+i*(h+27)+27))
 for i,(r,_,_) in enumerate(rows):d.text((10,77+i*(h+27)+4),r,font=fnt(15),fill='#233648')
 g.save(D/'outer-order'/f'v8-fixed-{kind}-comparison.jpg',quality=93,subsampling=0)
fourboard('head',[('Actual nominal source head illustration',None,0),('V6b prior native',n0,1),('V7b source-only geometry rejected',n1,1),('V8 local two-sheet order result',n2,1)])
fourboard('full',[('Actual nominal source full-body illustration',None,0),('V6b prior full role (59,960T)',n0,0),('V8 actual full role same 59,960T',n2,0)])
