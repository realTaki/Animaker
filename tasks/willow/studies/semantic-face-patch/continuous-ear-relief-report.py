"""Actual old/new ordinary pinna and true physical clay/visible outer region.
Same original source frames/camera, no source inner depth from color. Actual
ear geometry is locally isolated; no appearance changes."""
import os
from pathlib import Path
import ast,json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(Path(__file__).resolve().parents[4]/'dist/face-semantic-study')));S=.414/350;H,W=350,280;cams=json.loads((D/'continuous-base-source-observations.json').read_text())['camera']
frames=[0,50,80,140,190,210];old='continuous-broad-orbit-full';stem='continuous-ear-clearance';p0=json.loads((D/(old+'-mesh.json')).read_text())[:11];p1=json.loads((D/(stem+'-mesh.json')).read_text())[:11]
tree=ast.parse(Path(__file__).with_name('continuous-lower-geography.py').read_text())
for name in ('project','raster','edge'):
 fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==name);exec(compile(ast.Module(body=[fn],type_ignores=[]),'<existing actual diagnostic raster>','exec'),globals())
boxes={0:(205,175,250,242,7),50:(173,175,226,242,7),80:(108,175,160,242,7),140:(203,175,253,242,8),190:(101,175,153,242,8),210:(48,175,105,242,8)}
act=Image.open(D/(stem+'-actual.png')).convert('RGB');assert act.size==(1680,1400)
w,h,pad=160,205,25;full=Image.new('RGB',(w*6,6*(h+pad)),(25,32,46));d=ImageDraw.Draw(full);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',15)
heads=['Actual source: coherent helix, inner C ridge and concha','Earlier exact physical clay','New connected relief: actual clay, no color','Earlier ordinary fixed-color ear','New actual ordinary glTF: prior fixed colors unchanged','Actual model visible ear outer shape on source: old blue / new green']
for j,s in enumerate(heads):d.text((8,5+j*(h+pad)),s,font=font,fill='white')
R={}
for i,f in enumerate(frames):
 rgb=Image.open(D/f'source-bare-{f}.jpg').resize((W,H)).convert('RGB');x0,y0,x1,y1,k=boxes[f];box=(x0,y0,x1,y1)
 full.paste(rgb.crop(box).resize((w,h)),(w*i,pad))
 for j,row in enumerate([2,3,0,1],1):full.paste(act.crop((i*W+x0,row*H+y0,i*W+x1,row*H+y1)).resize((w,h)),(i*w,j*(h+pad)+pad))
 m=[];allm=[]
 for p in (p0,p1):
  _,ow=raster(f);m.append(ow==k);allm.append(ow>=0)
 u=m[0]|m[1];a=np.asarray(rgb).copy();a[edge(m[0])]=[0,157,250];a[edge(m[1])]=[0,228,132]
 full.paste(Image.fromarray(a).crop(box).resize((w,h)),(i*w,5*(h+pad)+pad))
 def bbox(m):
  y,x=np.where(m);return None if not len(x)else [int(x.min()),int(y.min()),int(x.max()),int(y.max())]
 R[f]={'actualNearEarPart':k,'oldNewVisiblePixels':[int(q.sum())for q in m],'visibleEarIoU':float((m[0]&m[1]).sum()/u.sum())if u.any()else None,'oldNewBoundingBoxPx':[bbox(q)for q in m],'fullPhysicalSilhouettePixelXor':int((allm[0]^allm[1]).sum())}
full.save(D/(stem+'-board.jpg'),quality=94)
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
r={'scope':'Actual matched source closeups with ordinary GLTFLoader baseline/candidate and independently true physical empty-pigment clay; same existing fixed ear color. Actual visible ear outer mask is only model-side shape preservation, not source true 3D.','actualGlbSha256':sha(D/(stem+'.glb')),'actualStockScreenshotSha256':sha(D/(stem+'-actual.png')),'boardSha256':sha(D/(stem+'-board.jpg')),'views':R}
(D/(stem+'-visual-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');print(r)
