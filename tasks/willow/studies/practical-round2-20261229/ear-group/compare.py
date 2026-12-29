from pathlib import Path
import json,sys
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from scipy.ndimage import binary_erosion
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster,draw
C=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json')));obs=json.load(open(D/'ear-group/observations.json'));points=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/observations.json')));hook=json.load(open(D/'crescent/source-boundaries.json'));plan=json.load(open(D/'ear-group/plan.json'));frames=[239,299,319,329];seq=[int(f)for f in C['cameras']]
cam={int(f):Camera(q['target_m'],q['picture_height_m'],q['yaw_deg'],q['pitch_deg'],size=(q['pixels'][1],q['pixels'][0]))for f,q in C['cameras'].items()};models={k:list(PosedGLB(D/p).parts())for k,p in [('V9','crescent/willow-v9.glb'),('V10','ear-group/willow-v10.glb')]};stocks={k:Image.open(D/p).convert('RGB')for k,p in [('V9','crescent/v9-film-stock.png'),('V10','ear-group/v10-film-stock.png')]};natives={k:v['native']for k,v in plan['owners'].items()};natives['hook']='Willow hair v2 | Cheek curl | viewer-right flared hook/0';colors={'broad':(0,194,212),'spike':(247,147,50),'hook':(81,189,110)}
font=lambda sz:ImageFont.load_default(size=sz)
W,H=420,265;R=[('Source','Original source video'),('V9','V9 before'),('V10','V10 new pair'),('overlay','Native visible owners / source outlines')];board=Image.new('RGB',(4*W,88+len(R)*(H+30)),(247,244,238));d=ImageDraw.Draw(board);d.text((10,5),'Willow | same source ear/temple group: two newly measured leaves and retained hook',font=font(24),fill='#203648');d.text((10,40),'Original film above, unchanged same-camera V9/V10 native stock. Bottom: cyan broad blade, amber small spike, green previously corrected hook. Colored outlines = source observation.',font=font(14),fill='#203648')
cl=Image.new('RGB',(4*W,88+2*(H+30)),(247,244,238));dc=ImageDraw.Draw(cl);dc.text((10,5),'Actual projected clay | measured ear group',font=font(24),fill='#203648');dc.text((10,40),'Real triangle surface from same cameras, V9 top / V10 bottom. Retains existing root and intermediate leaf.',font=font(14),fill='#203648')
for j,f in enumerate(frames):
 c=cam[f];i=seq.index(f);source=Image.open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_TIP_WORK}/f%d.png')%f).convert('RGB');allpts=[]
 for k in ['broad','spike']:
  if obs['frames'][str(f)][k]:allpts+=obs['frames'][str(f)][k]['left']+obs['frames'][str(f)][k]['right']
 allpts+=hook['boundaries'][str(f)]['upper']+hook['boundaries'][str(f)]['lower'];pts=np.asarray(allpts);x0=max(0,int(pts[:,0].min())-32);x1=min(560,int(pts[:,0].max())+19);y0=280;y1=425;crop=(x0,y0,x1,y1)
 def stock(k):return stocks[k].crop((i%4*560,i//4*720,i%4*560+560,i//4*720+720))
 p=models['V10'];PP,FF,o=join(p);names=[q.name for q in p];hit,_,_=raster(c(PP),FF,c.size,np.array([not q.two_sided for q in p])[o]);owner=o[np.maximum(hit,0)];arr=np.asarray(stock('V10')).copy()
 for k,n in natives.items():
  z=(hit>=0)&(owner==names.index(n));arr[z]=(arr[z]*.33+np.asarray(colors[k])*.67).astype('uint8');
  obj=obs['frames'][str(f)].get(k);lines=(hook['boundaries'][str(f)]['upper'],hook['boundaries'][str(f)]['lower'])if k=='hook'else(obj['left'],obj['right'])if obj else None
  if lines:
   tmp=Image.fromarray(arr);dd=ImageDraw.Draw(tmp);col=(240,42,119);dd.line([tuple(p)for p in lines[0]],fill=col,width=2);dd.line([tuple(p)for p in lines[1]],fill=col,width=2);arr=np.asarray(tmp).copy()
 ims=[source,stock('V9'),stock('V10'),Image.fromarray(arr)]
 for k,dr in [(board,d),(cl,dc)]:dr.text((j*W+6,68),f'f{f} {c.yaw:.1f} deg | '+('held-by-fit'if f in plan['held_by_fit']else'train'),font=font(14),fill='#203648')
 def paste(canvas,img,row):
  q=img.crop(crop);scale=min(W/q.width,H/q.height);q=q.resize((round(q.width*scale),round(q.height*scale)),Image.Resampling.LANCZOS);canvas.paste(q,(j*W+(W-q.width)//2,88+row*(H+30)+30))
 for i,im in enumerate(ims):paste(board,im,i)
 for i,k in enumerate(['V9','V10']):paste(cl,Image.fromarray(draw(models[k],c,passes=('clay',))['clay'].astype('uint8')),i)
for i,(_,label)in enumerate(R):d.text((10,88+i*(H+30)+5),label,font=font(16),fill='#203648')
for i,label in enumerate(['V9 prior native clay','V10 group native clay']):dc.text((10,88+i*(H+30)+5),label,font=font(16),fill='#203648')
board.save(D/'ear-group/v10-user-film-comparison.jpg',quality=95,subsampling=0);cl.save(D/'ear-group/v10-actual-film-clay.jpg',quality=94,subsampling=0)
W,H=280,430;fixed={k:Image.open(D/p)for k,p in [('Original carrier','preflight/old-stock.png'),('V9','crescent/v9-stock.png'),('V10','ear-group/v10-stock.png')] if (D/p).exists()}
for k,row in [('full',0),('head',1)]:
 bas=Image.new('RGB',(4*W,73+(1+len(fixed))*(H+28)),(247,244,238));dr=ImageDraw.Draw(bas);dr.text((10,5),'Willow | fixed full-role '+k+' actual comparison',font=font(24),fill='#203648');dr.text((10,37),'Source, actual prior and new native. Measured ear-group scope only, full character art remains incomplete.',font=font(14),fill='#203648')
 for j,yaw in enumerate([0,315,270,180]):
  dr.text((j*W+8,56),str(yaw)+'°',font=font(12),fill='#203648');ims=[Image.open(D/'source'/f'registered-{k}-{yaw:03}.png')]+[x.crop((j*W,row*H,(j+1)*W,(row+1)*H))for x in fixed.values()]
  for i,im in enumerate(ims):
   if im.size!=(W,H):im=im.resize((W,H),Image.Resampling.LANCZOS)
   bas.paste(im,(j*W,73+i*(H+28)+28))
 for i,lab in enumerate(['Nominal original reference']+list(fixed)):dr.text((10,73+i*(H+28)+6),lab,font=font(15),fill='#203648')
 bas.save(D/'ear-group'/f'v10-fixed-{k}-comparison.jpg',quality=93,subsampling=0)
