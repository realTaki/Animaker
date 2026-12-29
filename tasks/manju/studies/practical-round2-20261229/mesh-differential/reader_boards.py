"""Actual matched native stock/clay/visible P/I source comparison; no edits or tuning."""
from pathlib import Path
import sys,json
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
D=Path(__file__).parent;B=D.parent;S=B/'prior-assisted';sys.path.insert(0,str(S));import anatomical_fit as prev
from posed_glb import PosedGLB,join
from render_views import Camera,raster,clay,visible_edges,faces_us
C=PosedGLB(D/'candidate-mesh-differential.glb');A=PosedGLB(S/'candidate-prior-assisted.glb');V=prev.A;src=np.load(prev.ACQ);frames=prev.OBS['historicalRegressionFrames'];cfg=json.loads((D/'held-bare-config.json').read_text());stock=Image.open(D/'held-bare.png').convert('RGB');W,H=cfg['W'],cfg['H'];font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);title=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',22);mag=H/.38/(520/.273);M=np.array([[mag,0,W/2-prev.axis*mag],[0,mag,H/2-(1.61064-1.45)*H/.38-prev.top*mag]])

def render(m,f):
 pp=[p for p in m.parts()if not p.name.startswith(('new-hair.','hair.'))];P,F,o=join(pp);cam=Camera([0,1.45,0],.38,float(prev.YAW[f]),0,(H,W));pr=cam(P);tw=np.array([p.two_sided for p in pp])[o];h,_,z=raster(pr,F,(H,W),~tw);wire=visible_edges(pr,F[faces_us(pr,F)|tw],z,.38*.00075);return h>=0,clay(P,F,h,cam),wire

def overlay(rgb,m,sm):
 fg,_,wire=m;out=rgb.copy();out[sm^binary_erosion(sm)]=[240,44,65];out[fg^binary_erosion(fg)]=[34,145,226];out[wire]=[22,121,157];return out

def create(cols,rows,heading):
 im=Image.new('RGB',(W*cols,46+rows*(H+25)),'white');d=ImageDraw.Draw(im);d.text((8,9),heading,font=title,fill='#18202b');return im,d

def put(im,d,c,r,img,lab):
 y=46+r*(H+25);im.paste(img,(c*W,y));d.text((c*W+4,y+H+3),lab,font=font,fill='#18202b')
N=len(frames);board,draw=create(N,7,'MANJU | actual held source, old role, V5, analytic warp and mesh-differential | no art pass');geo,gdraw=create(N,5,'Actual same-camera physical clay + visible topology | V5 / analytic / mesh-aware');compact,cdraw=create(3,6,'Actual historical held | source → V5 → analytic → mesh-aware | partial local only')
for i,f in enumerate(frames):
 ix=int(np.flatnonzero(src['frames']==f)[0]);rgb=src['rgb'][ix];paper=np.median(rgb[:30].reshape(-1,3),axis=0);s=cv2.warpAffine(rgb,M,(W,H),borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(paper.tolist()));sm=cv2.warpAffine(src['mask'][ix].astype('uint8'),M,(W,H),flags=cv2.INTER_NEAREST).astype(bool);v,a,c=[render(m,f)for m in (V,A,C)];lab=[f'Source f{f} ~{float(prev.YAW[f]-360):+.1f}', 'Old prior actual head','V5 stock','Analytic stock (reject)','Mesh differential stock','Mesh differential native clay','Source red / mesh actual blue+wire'];items=[Image.fromarray(s),*[stock.crop((i*W,j*H,(i+1)*W,(j+1)*H))for j in range(5)],Image.fromarray(overlay(s,c,sm))]
 for j,(im,l)in enumerate(zip(items,lab)):put(board,draw,i,j,im,l)
 for j,(im,l)in enumerate(zip([v[1],a[1],c[1],overlay(s,a,sm),overlay(s,c,sm)],['V5 true triangle clay','Analytic true triangle clay','Mesh true triangle clay','Analytic actual source wire','Mesh actual source wire'])):put(geo,gdraw,i,j,Image.fromarray(im),l)
 if i in (1,3,5):
  j=(i-1)//2
  for k,(im,l)in enumerate(zip([items[0],items[2],items[3],items[4],Image.fromarray(a[1]),Image.fromarray(c[1])],['Actual source','V5 stock','Analytic stock (reject)','Mesh stock','Analytic physical clay','Mesh physical clay'])):put(compact,cdraw,j,k,im,l)
board.save(D/'held-source-native-board.jpg',quality=92);geo.save(D/'held-clay-wire-board.jpg',quality=92);compact.save(D/'comparison-compact.jpg',quality=94)
# Actual styled role context and same source fixed cameras; existing actual source row preserved.
stock=Image.open(D/'body-bust.png').convert('RGB');sourceBoard=Image.open(B/'v5-head-hair-source-old-new.jpg');W,H=310,390;full,dr=create(4,5,'Manju actual unchanged body/groom | source and scoped face comparison; no art pass')
for c,yaw in enumerate((0,45,90,180)):
 for r in range(5):
  im=sourceBoard.crop((c*W,0,(c+1)*W,H))if r==0 else stock.crop((c*W,(r-1)*H,(c+1)*W,r*H));put(full,dr,c,r,im,[f'Actual source ~{yaw:+}','V5 native stock','Analytic native stock','Mesh native stock','Mesh native clay'][r])
full.save(D/'body-bust-reader.jpg',quality=93);print({p.name:prev.sha(p)for p in [D/'held-source-native-board.jpg',D/'held-clay-wire-board.jpg',D/'comparison-compact.jpg',D/'body-bust-reader.jpg']},flush=True)
