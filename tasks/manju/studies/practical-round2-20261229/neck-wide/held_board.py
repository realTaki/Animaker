"""Actual visible historical held source and same native indexed physical contour/owner, no fitting."""
from profile_base import *
from render_views import Camera,raster,clay
from posed_glb import join
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
G=json.load(open(D/'candidate-freeze.json'));C=PosedGLB(D/'candidate-neck-bridge.glb');A=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_ADAPTIVE_WORK}/candidate-neck-bridge.glb'));assert sha(D/'candidate-neck-bridge.glb')==G['candidateSHA256'];rec=json.load(open(D/'visible-source-evaluation.json'));a=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));src=pf['actualSourceGauge'];scale=src['pixelsPerM'];axis=src['axisRawX'];top=src['crownRawY'];mods={'old':M,'adaptiveShortDomain':A,'newWideProfile':C}
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',21);W,H=330,225;x0,y0=135,530;image=Image.new('RGB',(W*4,75+4*(H+27)),'white');draw=ImageDraw.Draw(image);draw.text((8,7),'Historical held visible throat: source skin edge (green), actual prior/candidate skin edge (blue)',font=bold,fill='#18202b');draw.text((8,39),'Same approximate fixed camera and source crop. Orange = native actual outer silhouette (includes clothing).',font=font,fill='#405066')
for j,f in enumerate([180,190]):
 i=int(np.flatnonzero(a['frames']==f)[0]);s=a['rgb'][i];rr=[r for r in rec['allActualSourceRows']if r['sourceFrame']==f and r['split']=='historic-held'];assert rr
 for col,name in enumerate(['source','old','adaptiveShortDomain','newWideProfile']):
  if name=='source':
   ov=s.copy();cl=s.copy()
  else:
   m=mods[name];ps=[v for v in m.parts()if not v.name.startswith('hair.')];P,F,o=join(ps);cam=Camera([0,1.61064,0],800/scale,float(a['yaw'][f]),0,(800,620));proj=cam(P);proj[:,:2]+=[axis-310,top-400];h,ba,dep=raster(proj,F,(800,620),np.array([not x.two_sided for x in ps])[o]);cl=clay(P,F,h,cam);ov=s.copy();mask=h>=0;ov[mask^binary_erosion(mask)]=[244,151,44]
  for z,p0 in enumerate([ov,cl]):
   tile=Image.fromarray(p0).crop((x0,y0,x0+W,y0+H));d=ImageDraw.Draw(tile)
   for r in rr:
    y=r['sourcePixelRow']-y0;xx=r['sourceObservedSkinEdgePixelX']-x0
    if z==0:d.ellipse((xx-3,y-3,xx+3,y+3),fill='#22bf62')
    if name!='source':
     x=r[name]['actualLocalSkinSectionRightX']-x0;d.ellipse((x-2,y-2,x+2,y+2),fill='#1989de')
     if z==0:d.line([(xx,y),(x,y)],fill='#087fce',width=1)
   yy=75+(j*2+z)*(H+27);image.paste(tile,(col*W,yy));lab={'source':'Actual source','old':'Old overlap','adaptiveShortDomain':'Adaptive narrow','newWideProfile':'Wide native'}[name];draw.text((col*W+4,yy+H+3),f'f{f} {lab} '+('overlay'if z==0 else 'actual indexed clay'),font=font,fill='#18202b')
image.save(D/'held-visible-source-board.jpg',quality=94)
print(sha(D/'held-visible-source-board.jpg'))
