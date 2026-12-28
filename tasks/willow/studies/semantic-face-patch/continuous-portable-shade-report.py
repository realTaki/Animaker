"""Actual stock GLTFLoader render vs original exact same physical GLB and
analytical shade. Source RGB/actual skin observation evaluation only; no fit.
"""
import os
from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
import runpy
raster=runpy.run_path(str(Path(__file__).with_name("continuous-fixed-shade.py")))["raster"]
D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(Path(__file__).resolve().parents[4]/'dist/face-semantic-study')));S='continuous-portable-shade';F=[0,50,80,140,190,210]
r=json.loads((D/(S+'-receipt.json')).read_text());assert hashlib.sha256((D/(S+'.glb')).read_bytes()).hexdigest()==r['newGlbSha256']
fr=json.loads((D/'continuous-fixed-shade-receipt.json').read_text());lit=np.asarray(fr['colorsRGB']['lit'],float);shade=np.asarray(fr['colorsRGB']['shade'],float)
im=Image.open(D/(S+'-actual.png')).convert('RGB');a=np.asarray(im);assert im.size==(1680,1400)and a.std()>10
def stats(A,B):
 return {'accuracy':float((A==B).mean()),'balancedAccuracy':float((A[B].mean()+(~A[~B]).mean())/2),'shadeIoU':float((A&B).sum()/max(1,(A|B).sum()))}
def label(rgb):return np.linalg.norm(rgb-shade,axis=1)<np.linalg.norm(rgb-lit,axis=1)
metrics={}
for i,f in enumerate(F):
 x=i*280;_,_,z,_,_,owner,valid=raster(f);B=z>0
 exact=valid & binary_erosion(owner==0,iterations=1)
 # All original selected clear source pixels and the same true skin owner;
 # independently report actual interior sampling against anti-alias edges.
 truth_img=np.zeros((350,280),bool);truth_img[valid]=B
 m={}
 for tag,M in [('allOriginalSelectedPixels',valid),('onePixelActualSkinInterior',exact)]:
  q=a[350:700,x:x+280][M].astype(float);p=a[700:1050,x:x+280][M].astype(float);z=truth_img[M]
  Q=label(q);P=label(p);m[tag]={'samples':len(z),'sourceShadowLabels':int(z.sum()),'analyticActual':stats(Q,z),'portableActual':stats(P,z),'actualRGBmeanAbsoluteDifference':float(abs(p-q).mean()),'actualRGBp95AbsoluteDifference':float(np.quantile(abs(p-q),.95)),'actualRGBmaxAbsoluteDifference':int(abs(p-q).max()),'actualShadeClassAgree':float((Q==P).mean())}
 metrics[f]=m
o=Image.new('RGB',(1680,4*(350+26)),(24,32,45));d=ImageDraw.Draw(o);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',21)
for j,t in enumerate(['Original source (first four shade-fit views, last two appearance checks)','Same original physical GLB ordinary standard lighting','Same exact physical GLB: standard portable opaque skin pigment and ordinary untouched other materials','Same exact physical GLB, actual uniform clay (for independent shape judgment)']):d.text((10,j*(350+26)+1),t,font=font,fill='white')
for i,f in enumerate(F):
 x=i*280;o.paste(Image.open(D/f'source-bare-{f}.jpg').resize((280,350)),(x,26))
 for j,k in enumerate([0,2,3],1):o.paste(im.crop((x,k*350,x+280,(k+1)*350)),(x,j*(350+26)+26))
o.save(D/(S+'-board.jpg'),quality=92)
rr={'scope':'Stock ordinary GLTFLoader actual six views; row1 only diagnostic source analytical field; row2 stock standard portable material with no override. Source labels RGB clear sample only, approximate camera, held for appearance only. All geometry same.',
'actualGlbSha256':r['newGlbSha256'],'actualPngSha256':hashlib.sha256((D/(S+'-actual.png')).read_bytes()).hexdigest(),'boardSha256':hashlib.sha256((D/(S+'-board.jpg')).read_bytes()).hexdigest(),'metrics':metrics}
(D/(S+'-readback.json')).write_text(json.dumps(rr,indent=2)+'\n');print(rr)
