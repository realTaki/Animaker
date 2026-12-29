"""Actual same camera source/old/new contour and source/stock color/clay/wire.
Source observation registration only (AI video yaw/drift approximate);
CPU geometry masks from exact native P/I; stock color independently loaded.
No output used to modify frozen candidate in this script."""
from pathlib import Path
import sys, time, json,hashlib
import numpy as np,cv2
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'))
sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB,join
from render_views import Camera,raster,clay,visible_edges,faces_us
T=time.monotonic();cv2.setNumThreads(1)
reg=json.loads(Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_SHARED_BODY_WORK}/registration.json')).read_text())
models={k:PosedGLB(v)for k,v in dict(old=__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'),early=__import__('os').path.expandvars('${ANIMAKE_MANJU_REBUILD_WORK}/manju-rebuild.glb'),current=D/'candidate-v3.glb').items()}
def mask_source(rgb):
 paper=np.median(np.concatenate([rgb[:35].reshape(-1,3),rgb[:,:20].reshape(-1,3),rgb[:,-20:].reshape(-1,3)]),axis=0)
 m=np.abs(rgb.astype(float)-paper).max(2)>25;l,n=ndi.label(m)
 m=l==1+int(np.argmax(ndi.sum(m,l,range(1,n+1))));m=ndi.binary_fill_holes(m)
 return m,paper
def source(f,shape,span,target,override=None):
 img=np.array(Image.open(D/f'source-film-f{f}.png').convert('RGB'));m,paper=mask_source(img)
 v=reg['views'].get(str(f),override)
 if v is None:raise ValueError(f)
 py=v['sourceCrownY'];px=v['centerX'];h=reg['height'];s=(v['sourceBottomY']-py)/h;W=shape[1];HH=shape[0]
 scale=HH/span/s;M=np.array([[scale,0,W/2-scale*px],[0,scale,HH/2-(1.6798-target[1])*HH/span-scale*py]])
 a=cv2.warpAffine(img,M,(W,HH),borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(paper.tolist()))
 b=cv2.warpAffine(m.astype(np.uint8),M,(W,HH),flags=cv2.INTER_NEAREST).astype(bool)
 return a,b,dict(frame=f,sourceAxisX=px,sourceCrownY=py,pixelWorldScale=s,approximateYaw=v['yawNominal'])
def render(m,yaw,target,span,shape,headOnly=False):
 pp=m.parts()
 if headOnly:pp=[a for a in pp if not a.name.startswith(('new-hair.','hair.'))]
 P,F,owner=join(pp);c=Camera(target,span,yaw,0,shape);pr=c(P)
 h,bar,depth=raster(pr,F,shape,np.array([not p.two_sided for p in pp])[owner])
 fg=h>=0;wire=visible_edges(pr,F[faces_us(pr,F)|np.array([p.two_sided for p in pp])[owner]],depth,span*.00075)
 return {'mask':fg,'wire':wire,'clay':clay(P,F,h,c)}
def contour(x):return x^ndi.binary_erosion(x)
def met(a,b):
 A=contour(a);B=contour(b);d0=ndi.distance_transform_edt(~A)[B];d1=ndi.distance_transform_edt(~B)[A]
 return dict(iou=float((a&b).sum()/(a|b).sum()),meanSymmetricContourPx=float((d0.mean()+d1.mean())/2),p95SymmetricContourPx=float(np.quantile(np.r_[d0,d1],.95)))
def overlay(src,sm,actual):
 im=src.copy();im[contour(sm)]=[238,38,66];im[contour(actual['mask'])]=[35,143,233]
 im[actual['wire']]=[22,121,157]
 return im
def crop_stock(path,W,H,row,col):
 im=Image.open(path).convert('RGB');return np.array(im.crop((col*W,row*H,(col+1)*W,(row+1)*H)))
def board(rows,labels,name):
 W=rows[0][0].shape[1];H=rows[0][0].shape[0];C=len(rows[0]);im=Image.new('RGB',(C*W,len(rows)*(H+24)),'white');d=ImageDraw.Draw(im)
 for r,row in enumerate(rows):
  for c,a in enumerate(row):
   im.paste(Image.fromarray(a),(c*W,r*(H+24)));d.text((c*W+5,r*(H+24)+H+4),labels[r][c],fill='#18202b')
 im.save(D/name,quality=91)
# Full actual stock board; historical source-only registration known from C.
full=[(0,0),(43,45),(65,90),(130,180),(195,-90),(217,-45)]
shape=(450,244);span=1.8635136476;target=[0,.84536,0]
rows=[[]for _ in range(6)];lbl=[[]for _ in rows];rec=[];stock=D/'candidate-v3-full.png'
for c,(f,yaw)in enumerate(full):
 s,sm,reg0=source(f,shape,span,target);old=render(models['old'],yaw,target,span,shape);new=render(models['current'],yaw,target,span,shape);ear=render(models['early'],yaw,target,span,shape)
 items=[s,crop_stock(stock,244,450,0,c),crop_stock(stock,244,450,1,c),crop_stock(stock,244,450,2,c),crop_stock(stock,244,450,3,c),overlay(s,sm,new)]
 names=[f'Source f{f} approximate {yaw}', 'Prior full 43k T', 'Same measured body baseline', 'New stock native 34k T', 'New native clay','Source red / current blue & wire']
 for k,v in enumerate(items):rows[k].append(v);lbl[k].append(names[k])
 rec.append(dict(registration=reg0,priorEarly=met(sm,ear['mask']),sameBody=met(sm,old['mask']),new=met(sm,new['mask'])))
 for name,mm in [('source',sm),('old',old['mask']),('new',new['mask'])]:Image.fromarray(mm.astype('uint8')*255).save(D/f'full-mask-f{f}-{name}.png')
board(rows,lbl,'checkpoint-full-source-old-new.jpg')
# Actual close source hair f85 is nearer-profile, explicit separate approximate registration.
shape=(390,310);span=.72;target=[0,1.36,0];rows=[[]for _ in range(6)];lbl=[[]for _ in rows];bust=[];stock=D/'candidate-v3-stock.png'
for c,(f,yaw)in enumerate([(0,0),(43,45),(85,90),(130,180)]):
 sourceOverride={'sourceCrownY':68,'sourceBottomY':1201,'centerX':380.0,'yawNominal':90}
 s,sm,reg0=source(f,shape,span,target,sourceOverride);old=render(models['old'],yaw,target,span,shape);new=render(models['current'],yaw,target,span,shape);items=[s,crop_stock(stock,310,390,0,c),crop_stock(stock,310,390,1,c),crop_stock(stock,310,390,2,c),crop_stock(stock,310,390,3,c),overlay(s,sm,new)]
 for k,v in enumerate(items):
  rows[k].append(v);lbl[k].append([f'Actual source f{f} ~{yaw}','Same body old face/hair','V2 structure before face repair','Current native stock color','Current native clay','Actual silhouette + visible wire'][k])
 bust.append(dict(registration=reg0,old=met(sm,old['mask']),current=met(sm,new['mask'])))
 for n,mm in [('source',sm),('old',old['mask']),('new',new['mask'])]:Image.fromarray(mm.astype('uint8')*255).save(D/f'bust-mask-f{f}-{n}.png')
board(rows,lbl,'checkpoint-head-hair-source-old-new.jpg')
r={'scope':'Actual native P/I CPU same-camera raster masks vs original AI film approximate source-only height/crown/axis registration; stock Three color independent. No true camera or held source 3D. f65 nominal90 historically non-profile; f85 near profile display has source-only approximate gauge. Whole previous 43k comparator and current same-body B separate. Native color not used for silhouette segmentation.','currentSHA256':hashlib.sha256((D/'candidate-v3.glb').read_bytes()).hexdigest(),'full':rec,'bust':bust,'elapsedSeconds':time.monotonic()-T}
(D/'checkpoint-visual-metrics.json').write_text(json.dumps(r,indent=2)+'\n');print('actual metrics',r['elapsedSeconds'],[(x['sameBody']['iou'],x['new']['iou'])for x in rec],flush=True)
