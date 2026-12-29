"""Final source-registered reader boards; no model edits or selection."""
import hashlib,sys,json,cv2
import numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage as ndi
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster,visible_edges,faces_us
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',15)
head=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',20)
# Crop the old embedded stock text strip (incorrect asset alias v3 but actual v4 hash correct), retain exact original RGB raw source files and all actual scores.
S=Image.open(D/'v5-head-hair-source-old-new.jpg').convert('RGB');stock=Image.open(D/'candidate-v5-stock.png').convert('RGB'); W,H=310,390
out=Image.new('RGB',(W*4,(H+14)*6+44),'white');dr=ImageDraw.Draw(out);dr.text((8,9),'MANJU | ROUND 2 | 34,824 triangles | actual native V5 (WIP)',font=head,fill='#18202b')
labels=['Actual source film (approx. registration)','Prior same-body role','V4 earlier oral artifacts','V5 final stock color','V5 final native clay','Source red / actual blue & wire']
for r in range(6):
 for c,yaw in enumerate([0,45,90,180]):
  if r in (0,5):im=S.crop((c*W,r*(H+24),(c+1)*W,r*(H+24)+H));hh=H
  else:im=stock.crop((c*W,(r-1)*H,(c+1)*W,r*H-20));hh=H-20
  yy=44+r*(H+14);out.paste(im,(c*W,yy));dr.text((c*W+6,yy+hh+2),f'{labels[r]} | {yaw:+d}',font=font,fill='#18202b')
out.save(D/'final-bust-reader.jpg',quality=94)
# Bare source registered at historical actual fitted source gauge, no new camera estimation from candidate.
a=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));pre=json.load(open(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/preflight.json')));g=pre['global_alignment'];axis=g['axis']+g['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];cfg=json.load(open(D/'final-bare-source-config.json'));stock=Image.open(D/'final-bare-source.png').convert('RGB');W,H=cfg['W'],cfg['H'];C=cfg['cols'];span=.38;target=[0,1.45,0];N=5;mag=H/span/(520/.273);M=np.array([[mag,0,W/2-axis*mag],[0,mag,H/2-(1.61064-target[1])*H/span-top*mag]])
out=Image.new('RGB',(W*C,(H+26)*5+44),'white');dr=ImageDraw.Draw(out);dr.text((8,8),'Actual bare head source | fixed historical source gauge | prior vs round-2 V5 | native geometry',font=head,fill='#18202b')
models={k:PosedGLB(p)for k,p in cfg['assets'].items()};r=[]
def border(m):return m^ndi.binary_erosion(m)
def render(m,yaw):
 ps=[p for p in m.parts()if not p.name.startswith(('hair.','new-hair.'))];P,F,owner=join(ps);c=Camera(target,span,yaw,0,(H,W));pr=c(P);hf,bar,z=raster(pr,F,(H,W),np.array([not p.two_sided for p in ps])[owner]);w=visible_edges(pr,F[faces_us(pr,F)|np.array([p.two_sided for p in ps])[owner]],z,span*.00075);return hf>=0,w
for j,f in enumerate([0,45,70,90,138]):
 yaw=cfg['views'][j]['yaw'];i=int(np.flatnonzero(a['frames']==f)[0]);rgb=a['rgb'][i];paper=np.median(rgb[:30].reshape(-1,3),axis=0);src=cv2.warpAffine(rgb,M,(W,H),borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(paper.tolist()));sm=cv2.warpAffine(a['mask'][i].astype('uint8'),M,(W,H),flags=cv2.INTER_NEAREST).astype(bool);new,wire=render(models['new'],yaw);old,_=render(models['old'],yaw)
 overlay=src.copy();overlay[border(sm)]=[240,44,70];overlay[border(new)]=[20,139,225];overlay[wire]=[22,121,157]
 for k,img in enumerate([Image.fromarray(src),stock.crop((j*W,0,(j+1)*W,H)),stock.crop((j*W,H,(j+1)*W,2*H)),stock.crop((j*W,2*H,(j+1)*W,3*H)),Image.fromarray(overlay)]):
  y=44+k*(H+26);out.paste(img,(j*W,y));dr.text((j*W+6,y+H+3),[f'Source f{f} actual ~{yaw:+.1f}', 'Prior same-body head', 'V5 native fixed pigment','V5 native clay','Source red / actual blue + wire'][k],font=font,fill='#18202b')
 # Source bare jaw/neck vary, use head region above declared source common chin (crown+520); no fit here.
 chin=int(round(H/2-(1.61064-.273-target[1])*H/span));s=sm[:chin];aa=old[:chin];bb=new[:chin]
 def met(x):return float((x&s).sum()/(x|s).sum())
 r.append(dict(frame=f,yawApprox=yaw,priorHeadSilhouetteIOU=met(aa),finalV5HeadSilhouetteIOU=met(bb),cropChinY=chin))
out.save(D/'final-bare-head-reader.jpg',quality=94)
(D/'final-bare-head-reader.json').write_text(json.dumps({'sourceAcquisitionSHA256':hashlib.sha256(Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz')).read_bytes()).hexdigest(),'sourceGauge':'historical fixed approximate yaw and common source crown/head-height; original role source reused, not new blind held; no independent geometry truth','captureSHA256':hashlib.sha256((D/'final-bare-source.png').read_bytes()).hexdigest(),'displayOnlyBustLabelRepair':'embedded earlier alias v3 was V4 checksum, original capture and raw metric output untouched; reader drops the 20px text strip and labels V4','headROI':r},indent=2)+'\n')
