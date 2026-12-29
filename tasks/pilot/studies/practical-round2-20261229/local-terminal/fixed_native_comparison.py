"""Post-fit actual historical native projection/pose-view regression, not held source truth.
Frozen camera target and scale from previous role WIP. No image-derived edit or fitting."""
from pathlib import Path
import json,hashlib,sys,time
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt
D=Path(__file__).resolve().parent
O=Path(__import__('os').environ['ANIMAKE_PILOT_ROUND2_WORK'])
R=Path(__import__('os').environ['ANIMAKE_REPO'])
sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=O/'stage/pilot-motion.glb';new=D/'results/pilot-terminal-local.glb'
assert sha(old)=='2f42c32feb0562c929f972d9634cc75b6a90155dcb9e8071fdbaf9d7b7a571d9'
assert sha(new)=='6a5907bc265904f2d18f4226e2c38028b708a014922dde235d328c23f823aafe'
reg=json.loads((O/'stage/actual-comparison-receipt.json').read_text()); ar=json.loads((O/'stage/art-comparison-receipt.json').read_text())
def load(path):
 g=PosedGLB(path);parts=g.parts();P,F,owner=join(parts)
 one=np.repeat([not p.two_sided for p in parts],[len(p.triangles) for p in parts])
 target=[k for k,p in enumerate(parts) if p.name=='Hair.TempleCurtain.R/0']
 if not target:
  print([p.name for p in parts if 'TempleCurtain.R' in p.name]);raise ValueError('target')
 return P,F,owner,one,target[0]
def scores(a,b):
 ea=a&~cv2.erode(a.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool);eb=b&~cv2.erode(b.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
 return {'iou':float((a&b).sum()/(a|b).sum()),'symmetricContourMAEpx':float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())/2)}
P,F,owner,one,t=load(new);Pa,Fa,oa,sa,ta=load(old);assert np.array_equal(F,Fa) and np.array_equal(owner,oa)
out={'baselineSHA':sha(old),'candidateSHA':sha(new),'fullCameraReceiptSHA':sha(O/'stage/actual-comparison-receipt.json'),'bustCameraReceiptSHA':sha(O/'stage/bust-view.json'),'scope':'historical six nominal yaw projections; actual native masks, not source camera truth; same native P/I/motion registry','full':[],'bust':[]}
def render(P,F,one,cam):
 h,_,_=raster(cam(P),F,cam.size,one_sided=one);return h,h>=0
start=time.monotonic()
W,H=reg['globalSourceRegistration']['size']
for q in reg['sourceFrames']:
 f,y=q['frame'],q['yawApprox'];p=O/f'views/motion-mask-f{f}.png';s=O/f'views/source-mask-f{f}.png'
 assert sha(p)==next(r['maskSHA'] for r in ar['metrics'] if r['model']=='motion' and r['frame']==f)
 assert sha(s)==q['registeredMaskSHA']
 a=np.asarray(Image.open(p))>0;src=np.asarray(Image.open(s))>0
 cam=Camera(reg['globalSourceRegistration']['cameraTarget'],reg['globalSourceRegistration']['span'],y,0,(H,W));_,b=render(P,F,one,cam)
 m=D/f'views/terminal-mask-f{f}.png';Image.fromarray(b.astype(np.uint8)*255).save(m)
 out['full'].append({'frame':f,'yaw':y,'native':scores(a,b),'differencePx':int((a!=b).sum()),'sourceOld':scores(src,a),'sourceNew':scores(src,b),'candidateMaskSHA':sha(m)})
for y in [0,-45,-90,180,90,45]:
 cam=Camera([0,1.4,-.012],.62,y,0,(340,300))
 ha,a=render(Pa,Fa,sa,cam);hb,b=render(P,F,one,cam)
 vis=lambda h: (h>=0)&(owner[np.maximum(h,0)]==t)
 va,vb=vis(ha),vis(hb)
 out['bust'].append({'yaw':y,'native':scores(a,b),'maskDifferencePx':int((a!=b).sum()),'targetVisibleOldPx':int(va.sum()),'targetVisibleNewPx':int(vb.sum()),'targetVisibilityDifferencePx':int((va!=vb).sum())})
# Baseline stock bust rest is previous V3, and weight-only Motion pass leaves rest P and material unchanged.
baseline=Image.open(O/'views/bust-final-stock.png').convert('RGB');candidate=Image.open(D/'views/candidate-bust-stock.png').convert('RGB')
src=Image.open(O/'views/actual-bust-comparison.jpg').convert('RGB')
assert baseline.size==candidate.size==(1800,1020)
W,H=300,340
board=Image.new('RGB',(1800,5*H+140),'#eef0f4');d=ImageDraw.Draw(board);font=lambda i:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',i)
def lab(x,y,s,n=18):d.text((x,y),s,font=font(n),fill='#233b50')
lab(12,8,'Pilot · one source-conditioned terminal edit / actual native stock render',31);lab(12,48,'Nominal historical angles; original film bust-length and role length differ. Front X/Y retained. No full-groom art claim.',19)
for i,y in enumerate([0,-45,-90,180,90,45]):
 x=i*W;lab(x+5,80,f'{y:+}°')
 board.paste(src.crop((x,94,x+W,94+H)),(x,110))
 for j,im in enumerate([baseline,candidate,baseline,candidate]):
  k=0 if j<2 else H
  board.paste(im.crop((x,k,x+W,k+H)),(x,110+(j+1)*(H+6)))
 for j,s in enumerate(['Original source (approx.)','Prior role rest','Terminal-only rest','Prior clay','Terminal-only clay']):
  yy=110+j*(H+6);d.rectangle((x,yy,x+W,yy+24),fill='#eef0f4');lab(x+6,yy+2,s,16)
board=board.crop((0,0,1800,110+4*(H+6)+H));board.save(D/'results/actual-local-native-stock-comparison.jpg',quality=90,optimize=True)
out['stock']={str(p.relative_to(base)):sha(p)for p,base in [(O/'views/bust-final-stock.png',O),(D/'views/candidate-bust-stock.png',D),(O/'views/motion-after-stock.png',O),(D/'views/candidate-motion-stock.png',D),(D/'results/actual-local-native-stock-comparison.jpg',D)]}
out['seconds']=time.monotonic()-start
(D/'results/fixed-native-comparison.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
