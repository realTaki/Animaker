"""Actual stock ordinary ear color readback, no fit or physical change."""
import os
from pathlib import Path
import json,hashlib,runpy,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(Path(__file__).resolve().parents[4]/'dist/face-semantic-study')));S='continuous-ear-portable'
base=runpy.run_path(str(Path(__file__).with_name('continuous-ear-appearance.py')));raster=base['raster'];sample=base['earsamples']
im=Image.open(D/(S+'-actual.png')).convert('RGB');a=np.asarray(im);assert a.shape==(1400,1680,3)and a.std()>10
F=[0,50,80,140,190,210];out={}
for i,f in enumerate(F):
 *_,owner,_=raster(f);src,_,_,sel=sample(f,owner);x=i*280;prior=a[:350,x:x+280][sel].astype(float);new=a[700:1050,x:x+280][sel].astype(float)
 out[f]={'actualSourceEarSamples':len(src),'previousActualPBRRgbMAE':float(np.abs(prior-src).mean()),'newActualFixedEarRgbMAE':float(np.abs(new-src).mean())}
o=Image.new('RGB',(1680,4*(350+30)),(25,32,47));d=ImageDraw.Draw(o);f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',20)
for j,l in enumerate(['Original source (first four appearance fit, last two historical checks)','Prior standard skin pigment GLB with unmatched PBR ears','NEW actual standard GLB, same physical attached ears + fixed neutral ear colors','Actual unchanged physical clay, ear relief remains limited']):d.text((10,j*380+3),l,font=f,fill='white')
for i,fr in enumerate(F):
 x=i*280;o.paste(Image.open(D/f'source-bare-{fr}.jpg').resize((280,350)),(x,30))
 for j,k in enumerate([0,2,3],1):o.paste(im.crop((x,k*350,x+280,(k+1)*350)),(x,j*380+30))
o.save(D/(S+'-board.jpg'),quality=92)
r={'scope':'Stock actual portable ear color integration only; exact original geometry and skin field unchanged. No physically improved ear relief or dynamic illumination claim.','actualGlbSha256':hashlib.sha256((D/(S+'.glb')).read_bytes()).hexdigest(),'boardSha256':hashlib.sha256((D/(S+'-board.jpg')).read_bytes()).hexdigest(),'earActualSourceRgb':out}
(D/(S+'-readback.json')).write_text(json.dumps(r,indent=2)+'\n');print(r)
