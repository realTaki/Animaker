"""Actual source/old/new fixed-camera descriptive silhouette & visual board.
AI-generated source art is nominally registered; metrics not native 3-D truth."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import label,binary_closing,binary_fill_holes,binary_erosion,distance_transform_edt
D=Path(__file__).resolve().parent.parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'))
sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB;from render_views import Camera,draw
tw,th=280,430
g=json.loads((D/'preflight/source-gauge.json').read_text())
yaws=[0,315,270,180]
orig=Image.open(R/'tasks/willow/inputs/views/body/full-body-four-view.png').convert('RGB').resize((1350,900),Image.Resampling.LANCZOS)
def edge(m):return m&~binary_erosion(m)
def source_mask(im):
 a=np.array(im,dtype=np.int16);bg=np.median(np.concatenate((a[:5].reshape(-1,3),a[-5:].reshape(-1,3),a[:,:4].reshape(-1,3),a[:,-4:].reshape(-1,3))),axis=0)
 m=np.max(abs(a-bg),axis=2)>24;m=binary_closing(m,iterations=2);l,n=label(m);counts=np.bincount(l.ravel());counts[0]=0
 return binary_fill_holes(l==counts.argmax())
def register_mask(im,A):
 return np.asarray(Image.fromarray(source_mask(im).astype('uint8')*255).transform((tw,th),Image.Transform.AFFINE,A,Image.Resampling.NEAREST))>0
full_masks=[];head_masks=[]
for j,yaw in enumerate(yaws):
 left,right,x,y,crown=g['body_sheet']['anchor_rows'][j];scale=1.70*(th/1.9)/(y-crown);ground=th/2+.90*th/1.9
 A=(1/scale,0,x-left-tw/2/scale,0,1/scale,y-ground/scale)
 full_masks.append(register_mask(orig.crop((left,0,right,900)),A))
 a=g['head_sheet'][str(yaw)];im=Image.open(D/'source'/f'sheet-head-{yaw:03}.png').convert('RGB');im=im.crop((0,0,im.width,394 if yaw==0 else 380 if yaw in [180,315,270]else 393))
 mpp=a['scale_m_per_px'];sc=th/.76*mpp
 A=(1/sc,0,a['x0_px']-tw/2/sc,0,1/sc,a['y_anchor_px']+(a['anchor_world_y_m']-1.45)/mpp-th/2/sc)
 head_masks.append(register_mask(im,A))
# Upper head above 1.44m only; generated bust crop has no full hair tail support.
world_y=1.45+(th/2-(np.arange(th)+.5))*.76/th
roi=(world_y>=1.44)&(world_y<=1.82)
def score(s,m,upper=False):
 if upper:s=s&roi[:,None];m=m&roi[:,None]
 e,f=edge(s),edge(m)
 return dict(IoU=float((s&m).sum()/max((s|m).sum(),1)),contour_px=float((distance_transform_edt(~f)[e].mean()+distance_transform_edt(~e)[f].mean())/2),source_pixels=int(s.sum()),model_pixels=int(m.sum()))
models={'old-carrier':Path(__import__('os').path.expandvars('${ANIMAKE_WILLOW_REAR_RETURN_WORK}/candidate.glb')),'v1':D/'run/willow-r2-v1.glb','v2':D/'run/willow-r2-v2.glb','v3':D/'run/willow-r2-v3.glb'}
results={};masks={}
for name,path in models.items():
 parts=list(PosedGLB(path).parts());F=[];H=[]
 for yaw in yaws:
  F.append(draw(parts,Camera([0,.90,0],1.90,yaw,0,size=(th,tw)),passes=())['mask'])
  H.append(draw(parts,Camera([0,1.45,0],.76,yaw,0,size=(th,tw)),passes=())['mask'])
 masks[name]=(F,H)
 results[name]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'full_by_yaw':[score(s,m)for s,m in zip(full_masks,F)],'upper_head_by_yaw':[score(s,m,True)for s,m in zip(head_masks,H)]}
 for k in ('full','upper_head'):
  x=results[name][k+'_by_yaw'];results[name][k+'_mean_IoU']=float(np.mean([a['IoU']for a in x]));results[name][k+'_mean_contour_px']=float(np.mean([a['contour_px']for a in x]))
# Exact source and stock native color/clay screenshots. Preserve original registered figure crop.
source_full=[Image.open(D/'source'/f'registered-full-{y:03}.png').convert('RGB')for y in yaws]
source_head=[Image.open(D/'source'/f'registered-head-{y:03}.png').convert('RGB')for y in yaws]
screens={'old-carrier':Image.open(D/'preflight/carrier-stock.png').convert('RGB'),'prior-8f8a':Image.open(D/'preflight/old-stock.png').convert('RGB'),**{k:Image.open(D/'run'/f'{k}-stock.png').convert('RGB')for k in ('v1','v2','v3')}}
def tiles(k,r):return [screens[k].crop((j*tw,r*th,(j+1)*tw,(r+1)*th))for j in range(4)]
def overlay(im,s,old,new,upper=False):
 a=(np.array(im)*.62+255*.38).astype('uint8')
 if upper:s=s&roi[:,None];old=old&roi[:,None];new=new&roi[:,None]
 for m,c in [(s,(225,45,65)),(old,(227,145,38)),(new,(0,123,176))]:
  a[edge(m)]=c
 return Image.fromarray(a)
font=lambda n:ImageFont.load_default(size=n)
def board(labels,rows,p,title,sub):
 im=Image.new('RGB',(4*tw,76+len(labels)*(th+27)),(247,244,238));d=ImageDraw.Draw(im)
 d.text((10,6),title,font=font(23),fill='#233648');d.text((10,35),sub,font=font(14),fill='#233648')
 for j,l in enumerate(['Front 0°','Oblique 315°','Profile 270°','Rear 180°']):d.text((j*tw+10,55),l,font=font(13),fill='#233648')
 for i,(lab,row)in enumerate(zip(labels,rows)):
  y=76+i*(th+27);d.text((10,y+4),lab,font=font(15),fill='#233648')
  for j,v in enumerate(row):im.paste(v,(j*tw,y+27))
 im.save(p,quality=93,subsampling=0)
full_ov=[overlay(s,masksrc,old,n)for s,masksrc,old,n in zip(source_full,full_masks,masks['old-carrier'][0],masks['v3'][0])]
head_ov=[overlay(s,masksrc,old,n,True)for s,masksrc,old,n in zip(source_head,head_masks,masks['old-carrier'][1],masks['v3'][1])]
board(['Actual primary full-body sheet','Old 8f8a prior role (59,520 T)','Scoped cloth carrier 549e (59,756 T)','New practical v3 (58,796 T)','Actual contours: source red / carrier gold / v3 blue'],[source_full,tiles('prior-8f8a',0),tiles('old-carrier',0),tiles('v3',0),full_ov],D/'run/actual-full-comparison.jpg','Willow | actual second practical round','Same fixed nominal projection; retained native body/cloth and newly traced hair. Art not accepted.')
board(['Actual primary head-with-hair illustrations (upper crop)','Old groom on provisional cloth carrier','New v1 (first source-driven paired sheets)','New v2 (source-aware overlap/near-neck correction)','New v3 (matched cells, bounded smooth corrections)','v3 ordinary clay: actual native geometry','Upper head contours: source red / carrier gold / v3 blue'],[source_head,tiles('old-carrier',1),tiles('v1',1),tiles('v2',1),tiles('v3',1),tiles('v3',2),head_ov],D/'run/actual-head-iteration-comparison.jpg','Willow | real reference and measured layered hair','Same nominal camera and source-only registration; source head art cropped, no native target truth.')
(D/'run/actual-comparison-metrics.json').write_text(json.dumps({'scope':'Descriptive actual source art outer silhouette, source-side nominal fixed similarity, no per-model registration; upper ROI y>=1.44m only to respect cropped head illustrations. Whole silhouette includes retained body/face. No native 3D truth. Oblique seen but not fitted directly.','models':results,'yaw':yaws},indent=2))
for k,v in results.items():print(k,round(v['full_mean_IoU'],4),round(v['upper_head_mean_IoU'],4),round(v['upper_head_mean_contour_px'],2))
