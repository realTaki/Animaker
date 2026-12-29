"""Actual fixed source/native color/clay/wire neck comparison, no geometry edits."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB,join
from render_views import Camera,raster,clay,visible_edges,faces_us
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();A=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));C=PosedGLB(D/'candidate-neck-bridge.glb');a=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));pre=json.load(open(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/preflight.json')));axis=pre['global_alignment']['axis']+pre['global_alignment']['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];scale=520/.273;frames=[0,45,70,90,138];font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',21)

def render(m,f,target,span,H,W):
 p=[q for q in m.parts()if not q.name.startswith('hair.')];P,F,o=join(p);c=Camera(target,span,float(a['yaw'][f]),0,(H,W));pr=c(P);tw=np.array([q.two_sided for q in p])[o];h,b,z=raster(pr,F,(H,W),~tw);wire=visible_edges(pr,F[faces_us(pr,F)|tw],z,span*.00075);return h>=0,wire,clay(P,F,h,c),c

def board(W,H,rows,title):
 im=Image.new('RGB',(W*5,44+rows*(H+24)),'white');d=ImageDraw.Draw(im);d.text((8,7),title,font=bold,fill='#18202b');return im,d

def put(im,d,W,H,c,r,p,l):
 y=44+r*(H+24);im.paste(p,(c*W,y));d.text((c*W+4,y+H+3),l,font=font,fill='#18202b')

def srcimg(f,target,span,H,W):
 i=int(np.flatnonzero(a['frames']==f)[0]);rgb=a['rgb'][i];paper=np.median(rgb[:30].reshape(-1,3),axis=0);mag=H/span/scale;M=np.array([[mag,0,W/2-axis*mag],[0,mag,H/2-(1.61064-target[1])*H/span-top*mag]]);s=cv2.warpAffine(rgb,M,(W,H),borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(paper.tolist()));sm=cv2.warpAffine(a['mask'][i].astype('uint8'),M,(W,H),flags=cv2.INTER_NEAREST).astype(bool);return s,sm

def overlay(src,sm,actual):
 x=src.copy();m,w,_,_=actual;x[sm^binary_erosion(sm)]=[239,46,66];x[m^binary_erosion(m)]=[39,143,225];x[w]=[22,121,157];return x
for kind,target,span in [('bare',[0,1.45,0],.38),('neck-close',[0,1.358,0],.19)]:
 cfg=json.load(open(D/f'{kind}-config.json'));stock=Image.open(D/f'{kind}.png').convert('RGB');W,H=cfg['W'],cfg['H'];b,d=board(W,H,6,'Actual old source-shaped Manju | adaptive actual source-shaped neck transition');g,gg=board(W,H,4,'Actual same-camera physical triangle clay and visible wire, no material compensation')
 for i,f in enumerate(frames):
  s,sm=srcimg(f,target,span,H,W);o=render(A,f,target,span,H,W);n=render(C,f,target,span,H,W);items=[Image.fromarray(s),*[stock.crop((i*W,j*H,(i+1)*W,(j+1)*H))for j in range(4)],Image.fromarray(overlay(s,sm,n))];ls=[f'Actual source f{f} ~{float(a["yaw"][f]):+.1f}','Prior stock (overlap)','Adaptive bridge native stock','Prior native gray','Adaptive bridge native gray','Source red / bridge blue+wire']
  for j,(k,l)in enumerate(zip(items,ls)):put(b,d,W,H,i,j,k,l)
  for j,(k,l)in enumerate(zip([o[2],n[2],overlay(s,sm,o),overlay(s,sm,n)],['Prior true facet clay','Bridge true facet clay','Prior actual source wire','Bridge actual source wire'])):put(g,gg,W,H,i,j,Image.fromarray(k),l)
 b.save(D/f'{kind}-source-old-new.jpg',quality=94);g.save(D/f'{kind}-actual-clay-wire.jpg',quality=93)
# Styled native context: old and repaired source, original stock unchanged other parts. Source row from exact practical role board.
stock=Image.open(D/'groom.png').convert('RGB');source=Image.open(__import__('os').path.expandvars('${ANIMAKE_MANJU_ROUND2_WORK}/v5-head-hair-source-old-new.jpg'));W,H=310,390;im=Image.new('RGB',(4*W,44+4*(H+24)),'white');d=ImageDraw.Draw(im);d.text((8,7),'Old Manju role | same native face/eyes/hair/body; isolated adaptive neck bridge WIP',font=bold,fill='#18202b')
for j,yaw in enumerate((0,45,90,180)):
 for k in range(4):
  p=source.crop((j*W,0,(j+1)*W,H))if k==0 else stock.crop((j*W,(k-1)*H,(j+1)*W,k*H));put(im,d,W,H,j,k,p,[f'Actual source ~{yaw:+d}','Old native stock','Adaptive bridge native stock','Bridge native clay'][k])
im.save(D/'groom-source-old-new.jpg',quality=93)
print({p.name:sha(p)for p in sorted(D.glob('*-old-new.jpg'))+sorted(D.glob('*-actual-clay-wire.jpg'))},flush=True)
