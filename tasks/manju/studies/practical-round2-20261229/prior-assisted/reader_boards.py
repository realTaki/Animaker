"""Actual fixed-camera role comparison boards. No changes to models or observed data."""
from anatomical_fit import *
from render_views import clay,visible_edges,faces_us
from PIL import Image,ImageDraw,ImageFont
import cv2
from scipy.ndimage import binary_erosion
q=PosedGLB(D/'candidate-prior-assisted.glb');a=np.load(ACQ);cfg=json.loads((D/'held-bare-config.json').read_text());stock=Image.open(D/'held-bare.png').convert('RGB');f0=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);f1=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',22);W,H=cfg['W'],cfg['H'];frames=OBS['historicalRegressionFrames'];mag=H/.38/(520/.273);M=np.array([[mag,0,W/2-axis*mag],[0,mag,H/2-(1.61064-1.45)*H/.38-top*mag]])

def render(m,f):
 pp=[p for p in m.parts()if not p.name.startswith(('new-hair.','hair.'))];P,F,o=join(pp);c=Camera([0,1.45,0],.38,float(YAW[f]),0,(H,W));pr=c(P);tw=np.array([p.two_sided for p in pp])[o];h,b,z=raster(pr,F,(H,W),~tw);wire=visible_edges(pr,F[faces_us(pr,F)|tw],z,.38*.00075);return h>=0,clay(P,F,h,c),wire

def extrem(m):return m^binary_erosion(m)
C=len(frames);Rr=6;out=Image.new('RGB',(W*C,44+Rr*(H+25)),'white');d=ImageDraw.Draw(out);d.text((8,7),'MANJU | local ear + ocular prior-assisted refinement | ACTUAL historical regression, not blind | REJECT',font=f1,fill='#15202a');geo=Image.new('RGB',(W*C,44+4*(H+25)),'white');g=ImageDraw.Draw(geo);g.text((8,7),'ACTUAL geometry | same fixed cameras, no material compensation | V5 / local candidate',font=f1,fill='#15202a')
for c,f in enumerate(frames):
 ix=int(np.flatnonzero(a['frames']==f)[0]);rgb=a['rgb'][ix];paper=np.median(rgb[:30].reshape(-1,3),axis=0);src=cv2.warpAffine(rgb,M,(W,H),borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(paper.tolist()));sm=cv2.warpAffine(a['mask'][ix].astype('uint8'),M,(W,H),flags=cv2.INTER_NEAREST).astype(bool);bm,bcl,bw=render(A,f);cm,ccl,cw=render(q,f)
 bm0=src.copy();bm0[extrem(sm)]=[245,52,68];bm0[extrem(bm)]=[38,144,217];bm0[bw]=[22,120,156];cm0=src.copy();cm0[extrem(sm)]=[245,52,68];cm0[extrem(cm)]=[38,144,217];cm0[cw]=[22,121,157]
 imgs=[Image.fromarray(src),*[stock.crop((c*W,k*H,(c+1)*W,(k+1)*H))for k in range(4)],Image.fromarray(cm0)];labels=[f'Source f{f} ~{float(YAW[f]-360):+.1f}', 'Same role old prior', 'Round2 V5', 'Local candidate stock','Local candidate clay','Source red / candidate wire+blue']
 for r,(im,l)in enumerate(zip(imgs,labels)):
  yy=44+r*(H+25);out.paste(im,(c*W,yy));d.text((c*W+4,yy+H+3),l,font=f0,fill='#18202b')
 for r,(im,l)in enumerate(zip([bcl,ccl,bm0,cm0],['V5 physical CPU clay','Candidate physical CPU clay','V5 source overlay','Candidate source overlay'])):
  yy=44+r*(H+25);geo.paste(Image.fromarray(im),(c*W,yy));g.text((c*W+4,yy+H+3),l,font=f0,fill='#18202b')
out.save(D/'held-source-native-board.jpg',quality=93);geo.save(D/'held-clay-wire-board.jpg',quality=93)
# Body/she/face with actual same groom: source row from the previous original raw board, then exact stock compare.
stock=Image.open(D/'body-bust.png').convert('RGB');sourceBoard=Image.open(B/'v5-head-hair-source-old-new.jpg').convert('RGB');W,H=310,390;out=Image.new('RGB',(W*4,44+4*(H+25)),'white');dr=ImageDraw.Draw(out);dr.text((8,7),'MANJU | unchanged native body + 28 native locks; actual local face adjustment | REJECT',font=f1,fill='#15202a')
for j,yaw in enumerate((0,45,90,180)):
 for r in range(4):
  im=sourceBoard.crop((j*W,0,(j+1)*W,H))if r==0 else stock.crop((j*W,(r-1)*H,(j+1)*W,r*H));y=44+r*(H+25);out.paste(im,(j*W,y));dr.text((j*W+4,y+H+3),[f'Actual source ~{yaw:+}', 'V5 native stock','Candidate native stock','Candidate native clay'][r],font=f0,fill='#18202b')
out.save(D/'body-bust-reader.jpg',quality=93)
print({p.name:sha(p) for p in D.glob('*board.jpg')},flush=True)
