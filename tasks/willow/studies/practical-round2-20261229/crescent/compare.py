from pathlib import Path
import json,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster,draw
C=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json')));obs=json.load(open(D/'crescent/source-boundaries.json'))
frames=[239,299,319,329];allframes=[int(f)for f in C['cameras']]
cams={int(f):Camera(q['target_m'],q['picture_height_m'],q['yaw_deg'],q['pitch_deg'],size=(q['pixels'][1],q['pixels'][0]))for f,q in C['cameras'].items()}
name='Willow hair v2 | Cheek curl | viewer-right flared hook/0'
files={'V6b':'sleeve/willow-v6b.glb','V8':'outer-order/willow-v8.glb','V9':'crescent/willow-v9.glb'}
models={k:list(PosedGLB(D/p).parts())for k,p in files.items()}
stocks={k:Image.open(D/p).convert('RGB')for k,p in [('V6b','tip/v6b-film-stock.png'),('V8','outer-order/v8-film-stock.png'),('V9','crescent/v9-film-stock.png')]}
maskmetric={k:json.load(open(D/'crescent'/f'{k.lower()}-all7-mask.json'))['views']for k in ['V8','V9']}
traceids=next(x for x in json.load(open(D/'run/new-hair-meshes-v5b.json'))if x['name']=='Cheek curl | viewer-right flared hook');ts=np.array(traceids['railStations'])
def physical_guide(model):
 P=next(x.points for x in model if x.name==name);r=P[:len(ts)*8].reshape(12,8,3);q=r[:,2].copy();q[-1]=(r[-1,0]+r[-1,4])/2;return np.stack([np.interp(np.linspace(.69,1,81),ts,q[:,i])for i in range(3)],axis=-1)
guides={k:physical_guide(p)for k,p in models.items()}
def visible(k,c):
 p=models[k];P,F,o=join(p);idx=[q.name for q in p].index(name);hit,_,_=raster(c(P),F,c.size,np.array([not q.two_sided for q in p])[o]);return (hit>=0)&(o[np.maximum(hit,0)]==idx)
def stock(k,f):
 j=allframes.index(f);return stocks[k].crop((j%4*560,j//4*720,j%4*560+560,j//4*720+720))
def font(n):return ImageFont.load_default(size=n)
w,h=360,220
roles=['Actual source film','V6b earlier native','V8 measured guide and layer order','V9 measured asymmetric width','Same source, distal contour overlay: old amber / V9 cyan / actual source magenta']
board=Image.new('RGB',(4*w,83+len(roles)*(h+24)),(247,244,238));d=ImageDraw.Draw(board)
d.text((10,6),'Willow | source-guided crescent form refinement',font=font(24),fill='#233648')
d.text((10,39),'Same actual source film cameras. Fixed source guide/neighbor order, wider lower lobe, unchanged topology. Scoped result.',font=font(14),fill='#233648')
clay=Image.new('RGB',(4*w,83+3*(h+24)),(247,244,238));dc=ImageDraw.Draw(clay);dc.text((10,6),'Actual native clay | same source-film cameras',font=font(24),fill='#233648');dc.text((10,39),'Actual triangle form, same local crop and camera. Native material color removed; no source or geometry alteration.',font=font(14),fill='#233648')
for j,f in enumerate(frames):
 c=cams[f];b=obs['boundaries'][str(f)];poly=np.concatenate([np.array(b['upper']),np.array(b['lower'])[::-1]],axis=0)
 source=Image.open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_TIP_WORK}/f%d.png')%f).convert('RGB')
 g=c(guides['V8'])[:,:2];ss=np.concatenate([poly,c(guides['V6b'])[:,:2],g],axis=0);x0=max(0,int(ss[:,0].min())-39);x1=min(560,int(ss[:,0].max())+15);y0=303;y1=420
 imv3=visible('V8',c);imv9=visible('V9',c);src=Image.new('1',(c.size[1],c.size[0]));dd=ImageDraw.Draw(src);dd.polygon([tuple(q)for q in poly],fill=1);src=np.array(src)
 tangent=g[4]-g[0];tangent/=np.linalg.norm(tangent);YY,XX=np.mgrid[:c.size[0],:c.size[1]];roi=(XX+.5-g[0,0])*tangent[0]+(YY+.5-g[0,1])*tangent[1]>=0
 mn=poly.min(0)-8;mx=poly.max(0)+8;roi&=(XX+.5>=mn[0])&(XX+.5<=mx[0])&(YY+.5>=mn[1])&(YY+.5<=mx[1])
 a=(np.array(source)*.67+255*.33).astype('uint8')
 for k,v,color in [('source',src,(224,38,113)),('old',imv3,(220,138,35)),('new',imv9,(12,167,193))]:
  z=v&roi;z=z&~binary_erosion(z);a[z]=color
 ims=[source,stock('V6b',f),stock('V8',f),stock('V9',f),Image.fromarray(a)]
 labels=f'f{f} {c.yaw:.1f}° | '+('held-by-width-fit' if f in obs['held'] else'fit')
 for canvas,ds in [(board,d),(clay,dc)]:ds.text((j*w+8,60),labels,font=font(13),fill='#233648')
 v8=next(v for v in maskmetric['V8']if v['frame']==f);v9=next(v for v in maskmetric['V9']if v['frame']==f)
 for i,img in enumerate(ims):
  crop=img.crop((x0,y0,x1,y1));sc=min(w/crop.width,h/crop.height);crop=crop.resize((round(crop.width*sc),round(crop.height*sc)),Image.Resampling.LANCZOS)
  y=83+i*(h+24);board.paste(crop,(j*w+(w-crop.width)//2,y+24))
  if i==4:d.text((j*w+5,y+3),f'Visible region IoU {v8["IoU"]*100:.0f}% to {v9["IoU"]*100:.0f}%',font=font(12),fill='#233648')
 for i,k in enumerate(['V6b','V8','V9']):
  z=draw(models[k],c,passes=('clay',))['clay'];img=Image.fromarray(z.astype('uint8')).crop((x0,y0,x1,y1));s=min(w/img.width,h/img.height);img=img.resize((round(img.width*s),round(img.height*s)),Image.Resampling.LANCZOS);clay.paste(img,(j*w+(w-img.width)//2,83+i*(h+24)+24))
for i,r in enumerate(roles[:4]):d.text((10,83+i*(h+24)+4),r,font=font(15),fill='#233648')
for i,r in enumerate(['V6b actual prior clay','V8 actual order-corrected clay','V9 actual widened terminal clay']):dc.text((10,83+i*(h+24)+4),r,font=font(15),fill='#233648')
board.save(D/'crescent/v9-user-film-comparison.jpg',quality=94,subsampling=0);clay.save(D/'crescent/v9-actual-film-clay.jpg',quality=94,subsampling=0)
w,h=280,430
stockrole={k:Image.open(D/p)for k,p in [('V6b','sleeve/v6b-stock.png'),('V8','outer-order/v8-stock.png'),('V9','crescent/v9-stock.png')]}
def role_board(kind,r):
 ba=Image.new('RGB',(4*w,77+4*(h+27)),(247,244,238));dd=ImageDraw.Draw(ba);dd.text((10,5),'Willow | actual measured local form',font=font(24),fill='#233648');dd.text((10,37),'Fixed full role source/actual native cameras. New local crescent method evidence, not full art acceptance.',font=font(14),fill='#233648')
 for j,yaw in enumerate([0,315,270,180]):
  dd.text((j*w+8,56),str(yaw)+'°',font=font(12),fill='#233648')
  imgs=[Image.open(D/'source'/f'registered-{kind}-{yaw:03}.png')]+[im.crop((j*w,r*h,(j+1)*w,(r+1)*h))for im in stockrole.values()]
  for i,im in enumerate(imgs):
   if im.size!=(w,h):im=im.resize((w,h),Image.Resampling.LANCZOS)
   ba.paste(im,(j*w,77+i*(h+27)+27))
 for i,lab in enumerate(['Actual nominal source illustration','V6b original scoped native','V8 source/owner order native','V9 actual local asymmetric width native']):dd.text((10,77+i*(h+27)+4),lab,font=font(15),fill='#233648')
 ba.save(D/'crescent'/f'v9-fixed-{kind}-comparison.jpg',quality=93,subsampling=0)
role_board('head',1);role_board('full',0)
