from pathlib import Path
import sys,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import label,binary_closing,binary_fill_holes,binary_erosion,distance_transform_edt,binary_dilation
D=Path(__file__).resolve().parent.parent;R=D/'frozen-kit';sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB;from render_views import Camera,draw
g=json.loads((D/'preflight/source-gauge.json').read_text())['body_sheet']
orig=Image.open(__import__('os').path.expandvars('${ANIMAKE_REPO}/tasks/willow/inputs/views/body/full-body-four-view.png')).convert('RGB').resize((1350,900),Image.Resampling.LANCZOS)
yaws=g['yaw_nominal'];ww=Image.Resampling.LANCZOS
def srcmask(im):
 a=np.array(im,dtype=np.int16); bg=np.median(np.concatenate((a[:5].reshape(-1,3),a[-5:].reshape(-1,3),a[:,:4].reshape(-1,3),a[:,-4:].reshape(-1,3))),axis=0)
 m=np.max(abs(a-bg),axis=2)>24;m=binary_closing(m,iterations=2);l,n=label(m);c=np.bincount(l.ravel());c[0]=0
 return binary_fill_holes(l==c.argmax())
def edge(m):return m&~binary_erosion(m)
def src(j,w,h,span,target):
 left,right,ax,ground,crown=g['anchor_rows'][j]
 im=orig.crop((left,0,right,900));scale=(ground-crown)/1.7/(h/span)
 A=(scale,0,ax-left-w/2*scale,0,scale,ground-target*(ground-crown)/1.7-h/2*scale)
 # old gauge same fixed scale and torso target, white beyond panel.
 return im.transform((w,h),Image.Transform.AFFINE,A,Image.Resampling.BICUBIC,fillcolor=(247,244,238)),np.asarray(Image.fromarray(srcmask(im).astype('uint8')*255).transform((w,h),Image.Transform.AFFINE,A,Image.Resampling.NEAREST))>0
def score(s,m,roi=None):
 if roi is not None:s=s&roi;m=m&roi
 e,f=edge(s),edge(m)
 return dict(IoU=float((s&m).sum()/max((s|m).sum(),1)),mean_contour_px=float((distance_transform_edt(~f)[e].mean()+distance_transform_edt(~e)[f].mean())/2),source_pixels=int(s.sum()),actual_pixels=int(m.sum()))
selected=lambda v:v.name.startswith(('coat sleeve','turned sleeve cuff','off-shoulder turned collar'))
models={k:list(PosedGLB(D/p).parts())for k,p in {'V5b':'run/willow-r2-v5b.glb','V6b':'sleeve/willow-v6b.glb'}.items()}
font=lambda n:ImageFont.load_default(size=n)
def board(title,sub,labels,rows,w,h,out):
 canvas=Image.new('RGB',(4*w,76+len(labels)*(h+27)),(247,244,238));d=ImageDraw.Draw(canvas)
 d.text((10,6),title,font=font(23),fill='#233648');d.text((10,35),sub,font=font(14),fill='#233648')
 for j,l in enumerate(['Front 0°','Oblique 315°','Profile 270°','Rear 180°']):d.text((j*w+10,55),l,font=font(13),fill='#233648')
 for i,(lab,row)in enumerate(zip(labels,rows)):
  y=76+i*(h+27);d.text((10,y+4),lab,font=font(15),fill='#233648')
  for j,v in enumerate(row):canvas.paste(v,(j*w,y+27))
 canvas.save(D/'sleeve'/out,quality=93,subsampling=0)
def tiles(path,w,h,row):return [Image.open(D/path).convert('RGB').crop((i*w,row*h,(i+1)*w,(row+1)*h))for i in range(4)]
res={}
for kind,w,h,span,target in [('full',280,430,1.90,.90),('close',400,430,.80,1.08)]:
 SS=[];MS={k:[]for k in models};SL={k:[]for k in models};SRC=[];overlay=[];metrics=[]
 for j,yaw in enumerate(yaws):
  s,mask=src(j,w,h,span,target);SRC.append(s);SS.append(mask)
  cam=Camera([0,target,0],span,yaw,size=(h,w))
  for k,v in models.items():
   MS[k].append(draw(v,cam,passes=())['mask']);SL[k].append(draw([p for p in v if selected(p)],cam,passes=(),cull='none')['mask'])
  info={'yaw':yaw,'old':score(mask,MS['V5b'][j]),'new':score(mask,MS['V6b'][j])}
  if kind=='close':
   # fixed nominal baseline envelope, not candidate-dependent; whole-figure silhouette
   # within this sleeve-neighborhood ROI (not a source per-lock truth mask).
   roi=binary_dilation(SL['V5b'][j],iterations=24)
   info['sleeve_neighborhood_old']=score(mask,MS['V5b'][j],roi);info['sleeve_neighborhood_new']=score(mask,MS['V6b'][j],roi)
  metrics.append(info)
  a=(np.array(s)*.61+255*.39).astype('uint8')
  for m,col in [(SL['V5b'][j],(224,140,31)),(SL['V6b'][j],(12,123,181))]:a[edge(m)]=col
  overlay.append(Image.fromarray(a))
 if kind=='full':
  board('Willow | source-guided garment shape','Actual source and same full native cameras; exact whole role 59,960T throughout.',
        ['Actual primary reference','V5b previous, tapered tube','V6b sectional sleeve + folded cuff'],
        [SRC,tiles('run/v5b-stock.png',w,h,0),tiles('sleeve/v6b-stock.png',w,h,0)],w,h,'v6b-full-comparison.jpg')
 else:
  board('Willow | sectional sleeve and folded cuff','Nominal fixed source cameras; shoulder/wrist gauge unchanged. No full-cloth art acceptance.',
        ['Actual reference crop','V5b prior','V6b native: narrower upper, fuller later section, separate folded cuff','V6b actual native clay','Selected sleeve geometry contours (prior amber / V6b cyan) over actual source','V6b actual Idle@1 wire'],
        [SRC,tiles('sleeve/v5b-close.png',w,h,0),tiles('sleeve/v6b-close.png',w,h,0),tiles('sleeve/v6b-close.png',w,h,1),overlay,tiles('sleeve/v6b-close.png',w,h,2)],w,h,'v6b-close-comparison.jpg')
 res[kind]=metrics
r=json.load(open(D/'sleeve/v6b-build.json'))['sleeveSourceRows']
out={}
for n,rows in r.items():
 x=[p for p in rows if p['native_row']!=0]
 out[n]={k:{v:float(np.mean([abs(a[v]-a[k])for a in x]))for v in vs}for k,vs in [('source_width_mm',['old_width_mm','new_width_mm']),('source_profile_width_mm',['old_profile_width_mm','new_profile_width_mm'])]}
res['sectionFittedSourceWidthErrorMm']=out
res['sameCameraScope']='Source AI illustration nominal global similarity is unchanged; whole foreground masks, and fixed baseline sleeve-neighborhood dilation 24px (not segmented anatomical ground truth), no held native geometry. Two oblique/rear views not used in source profile construction. Fitted section width error is descriptive, not held metric.'
(D/'sleeve/v6b-comparison.json').write_text(json.dumps(res,indent=2));print(json.dumps(res['sectionFittedSourceWidthErrorMm'],indent=2))
for key in ('full','close'):
 for q in res[key]:print(key,q['yaw'],round(q['old']['IoU'],4),round(q['new']['IoU'],4),round(q.get('sleeve_neighborhood_old',{}).get('IoU',0),4),round(q.get('sleeve_neighborhood_new',{}).get('IoU',0),4))
