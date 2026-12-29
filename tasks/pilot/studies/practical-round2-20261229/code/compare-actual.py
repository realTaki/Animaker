"""Actual source film and exact native GLBs, fixed same orthographic model cameras. One global source height/crown registration.
AI source nominal rotation and arms-down pose not exact camera truth; all six masks and model geometry retained."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt
R=Path(sys.argv[1]);D=Path(__file__).parent;sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster,clay,visible_edges
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
model_paths={'priorDense':R/'tasks/pilot/exports/presentation-r212-r216.glb','priorWIP':R/'tasks/pilot/studies/skills-rebuild-20261228/candidate.glb','rebuildFirst':D/'stage/pilot-first-full.glb','rebuildRevision':D/'stage/pilot-revision-full.glb','final':D/'stage/pilot-round2.glb'}
roster=[(480,0),(528,-45),(544,-90),(608,180),(656,90),(688,45)]
H,W=500,300;span=1.89;target=[0,.84,0]
def src_mask(a):
 a=a.astype(float);bg=np.median(np.vstack([a[:12].reshape(-1,3),a[-12:].reshape(-1,3),a[:,:12].reshape(-1,3),a[:,-12:].reshape(-1,3)]),0);x=(np.linalg.norm(a-bg,axis=2)>23).astype(np.uint8)
 n,l,s,_=cv2.connectedComponentsWithStats(x,8);k=1+s[1:,4].argmax();m=(l==k).astype(np.uint8)
 # Only enclosed interior holes fill, exterior gap remains.
 n,l,s,_=cv2.connectedComponentsWithStats((1-m).astype(np.uint8),8)
 for i in range(1,n):
  xx,yy,ww,hh,aa=s[i]
  if xx>0 and yy>0 and xx+ww<m.shape[1] and yy+hh<m.shape[0]:m[l==i]=1
 return m,bg
a=np.array(Image.open(D/'views/frame480.png').convert('RGB'));m,bg=src_mask(a);yy,xx=np.nonzero(m);y0,y1=yy.min(),yy.max();xc=np.mean(np.nonzero(m[y0:y0+int((y1-y0)*.10)])[1]);ratio=(1.67-.005)*H/span/(y1-y0+1);top=H/2-(1.67-.84)*H/span
M=np.array([[ratio,0,W/2-ratio*xc],[0,ratio,top-ratio*y0]])
sources={};metrics=[]
for f,yaw in roster:
 a=np.array(Image.open(D/f'views/frame{f}.png').convert('RGB'));m,bg=src_mask(a)
 q=cv2.warpAffine(m,M,(W,H),flags=cv2.INTER_NEAREST,borderValue=0).astype(bool)
 pic=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(map(float,bg)))
 sources[f]={'mask':q,'image':pic}
 Image.fromarray(q.astype(np.uint8)*255).save(D/f'views/source-mask-f{f}.png')
def coords(mask):return cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
def boundary(mask):
 return mask & ~cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
def score(a,b):
 ea,eb=boundary(a),boundary(b)
 dtA=distance_transform_edt(~ea);dtB=distance_transform_edt(~eb)
 return {'iou':float((a&b).sum()/(a|b).sum()),'symmetricContourMAEpx':float((dtA[eb].mean()+dtB[ea].mean())/2),'sourceAreaPx':int(a.sum()),'nativeAreaPx':int(b.sum())}
native={};start=time.monotonic()
for label,path in model_paths.items():
 g=PosedGLB(path);parts=g.parts();P,F,owner=join(parts);one=np.repeat([not p.two_sided for p in parts],[len(p.triangles)for p in parts])
 print('actual native',label,len(P),len(F),sha(path),flush=True)
 for f,yaw in roster:
  cam=Camera(target,span,yaw,0,(H,W));xyz=cam(P);hit,bary,dep=raster(xyz,F,cam.size,one_sided=one);mask=hit>=0;Image.fromarray(mask.astype(np.uint8)*255).save(D/f'views/{label}-mask-f{f}.png')
  row={'model':label,'frame':f,'yawNominal':yaw,**score(sources[f]['mask'],mask)}
  # source masks reflect generated arms-down; secondary fixed center torso/leg range dampens arm pose but still approximate.
  roi=np.zeros((H,W),bool);roi[125:435,90:210]=True
  q=sources[f]['mask']&roi;z=mask&roi;row['fixedCoreROI_IoU']=float((q&z).sum()/(q|z).sum());metrics.append(row)
  native[label,f]=mask
  if label=='final':
   im=clay(P,F,hit,cam)
   wire=visible_edges(xyz,F,dep,.0009);im[wire]=[64,82,100]
   cv2.drawContours(im,coords(sources[f]['mask']),-1,(204,78,67),1)
   Image.fromarray(im).save(D/f'views/final-wire-overlay-f{f}.png')
 print(label,[(r['frame'],round(r['iou'],3))for r in metrics if r['model']==label],flush=True)
def font(n):return ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
def label(d,text,x,y,size=18):d.text((x,y),text,font=font(size),fill='#233b50')
# All actual stock same-camera views; no geometry fabricated or rerendered as pixel art.
prior=Image.open(D/'views/prior-dense-stock.png').convert('RGB')
wip=Image.open(D/'views/prior-wip-stock.png').convert('RGB')
final=Image.open(D/'views/full-final-stock.png').convert('RGB')
board=Image.new('RGB',(6*W,5*H+160),'#eef0f4');d=ImageDraw.Draw(board);label(d,'PILOT · practical round 2 | actual fixed-camera native comparison',14,8,30);label(d,'Generated original film  •  one global source registration from front crown/sole  •  approximate yaw; arms-down vs native bind pose',14,45,19)
for i,(f,yaw)in enumerate(roster):
 x=i*W;label(d,f'f{f}  {yaw:+}°',x+8,78,19)
 im=Image.fromarray(sources[f]['image']);board.paste(im,(x,108))
 board.paste(prior.crop((i*W,0,(i+1)*W,H)),(x,108+H+10))
 board.paste(wip.crop((i*W,0,(i+1)*W,H)),(x,108+2*(H+10)))
 board.paste(final.crop((i*W,0,(i+1)*W,H)),(x,108+3*(H+10)))
 board.paste(Image.open(D/f'views/final-wire-overlay-f{f}.png'),(x,108+4*(H+10)))
 for j,l in enumerate(['Actual design film','Previous 311,272 T','Round 1: 34,752 T','Round 2: 58,407 T','Actual wire + source outline']):
  yy=108+j*(H+10);d.rectangle((x,yy,x+W,yy+24),fill='#eef0f4');label(d,l,x+5,yy+2,15)
  if j in (1,2,3):
   mod={1:'priorDense',2:'priorWIP',3:'final'}[j];r=next(q for q in metrics if q['model']==mod and q['frame']==f);label(d,f'IoU {r["iou"]:.3f}',x+215,yy+2,14)
board.save(D/'views/actual-full-comparison.jpg',quality=91,optimize=True)
# Scoped actual head/hair comparison: source head clip approximate yaw and length, first/second/final actual stock.
busts=[Image.open(D/'views/bust-first-stock.png'),Image.open(D/'views/bust-revision-stock.png'),Image.open(D/'views/bust-final-stock.png')]
W2,H2=300,340;hroster=[(0,0,360),(45,-45,360),(89,-90,335),(138,180,360),(182,90,385),(209,45,360)]
b=Image.new('RGB',(W2*6,H2*5+125),'#eef0f4');d=ImageDraw.Draw(b);label(d,'Head / groom · actual source and three native iterations',12,7,29);label(d,'Bust-film framing disagrees with full-body hair length; full role length uses body film. Same model cameras across iterations.',12,42,18)
for i,(f,yaw,xc)in enumerate(hroster):
 x=i*W2;label(d,f'f{f}   {yaw:+}°',x+7,70,18)
 a=np.array(Image.open(D/f'views/frame{f}.png'));ratio=(.23/506)*H2/.62;M2=np.array([[ratio,0,W2/2-ratio*xc],[0,ratio,H2/2-(1.665-1.4)*H2/.62-ratio*181]])
 im=cv2.warpAffine(a,M2,(W2,H2),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(185,190,199));b.paste(Image.fromarray(im),(x,94))
 for j,z in enumerate(busts):b.paste(z.crop((x,0,x+W2,H2)),(x,94+(j+1)*(H2+6)))
 b.paste(busts[-1].crop((x,H2,x+W2,2*H2)),(x,94+4*(H2+6)))
 for j,l in enumerate(['Source hair clip','Initial 16 leaves','Rear width revision','Final 14 leaves','Final actual clay']):
  y=94+j*(H2+6);d.rectangle((x,y,x+W2,y+22),fill='#eef0f4');label(d,l,x+6,y+2,15)
b.save(D/'views/actual-bust-comparison.jpg',quality=92,optimize=True)
receipt={'modelSHA':{k:sha(p)for k,p in model_paths.items()},'sourceFrames':[{'frame':f,'yawApprox':yaw,'SHA':sha(D/f'views/frame{f}.png'),'registeredMaskSHA':sha(D/f'views/source-mask-f{f}.png')}for f,yaw in roster],'globalSourceRegistration':{'sourceF480CrownY':int(y0),'soleY':int(y1),'crownX':float(xc),'scale':ratio,'affine':M.tolist(),'cameraTarget':target,'span':span,'size':(W,H)},'metrics':metrics,'boards':{f:sha(D/'views'/f)for f in ['actual-full-comparison.jpg','actual-bust-comparison.jpg']},'physicalScope':'native actual topology raster ignoring material alpha cutouts, approximate source yaw & pose, all six same model cameras; not blinded held truth','runtimeSeconds':time.monotonic()-start}
(D/'stage/actual-comparison-receipt.json').write_text(json.dumps(receipt,indent=2));print('comparison',receipt['boards'],receipt['runtimeSeconds'],flush=True)
