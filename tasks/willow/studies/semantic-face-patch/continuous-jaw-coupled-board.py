"""Actual source, immutable ordinary GLB color and clay screenshots, and
independently decoded physical contour overlay. No new camera/fit."""
import os
from pathlib import Path
import ast,json,hashlib,numpy as np,struct
from PIL import Image,ImageDraw,ImageFont
D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(Path(__file__).resolve().parents[4]/'dist/face-semantic-study')));S=.414/350
frames=[0,50,80,140,190,210];cams=json.loads((D/'continuous-base-source-observations.json').read_text())['camera'];Y=np.arange(244,324,dtype=float)
tree=ast.parse(Path(__file__).with_name('continuous-jaw-region-check.py').read_text())
for name in ('read','outline'):
 x=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==name);exec(compile(ast.Module(body=[x],type_ignores=[]),'<actual stored GLB reader>','exec'),globals())
old='continuous-broad-orbit-full';c2='continuous-jaw-meridians';new='continuous-jaw-coupled'
a=Image.open(D/(c2+'-actual.png')).convert('RGB');b=Image.open(D/(new+'-actual.png')).convert('RGB');assert a.size==b.size==(1680,1400)
A=np.asarray(a);B=np.asarray(b);print('same actual paired OLD rows RGB exact',np.array_equal(A[:350],B[:350]),np.array_equal(A[700:1050],B[700:1050]))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ww,hh,pad=224,280,27;lh=135;oh=118;im=Image.new('RGB',(ww*6,4*(hh+pad)+3*(lh+pad)+oh+pad),(25,32,46));dr=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',16)
heads=['Historical source • fixed approximate source cameras','Previous ordinary full 3D head 46439898','Rejected C2-only redistribution 89a73410 • smoother but signature profile loss','Coupled original carrier f2d3cea9 • actual ordinary stock GLB','Baseline true physical clay (lower-face crop)','Rejected C2-only actual physical clay','Coupled candidate actual physical clay','Actual source overlay: previous cyan / rejected orange / coupled green / source magenta']
offsets=[i*(hh+pad)for i in range(4)]+[4*(hh+pad)+i*(lh+pad)for i in range(4)]
for off,t in zip(offsets,heads):dr.text((8,off+5),t,font=font,fill='white')
r=[read(s) for s in [old,c2,new]]
for i,f in enumerate(frames):
 x=i*280;z=i*ww;src=Image.open(D/f'source-bare-{f}.jpg').resize((280,350)).convert('RGB')
 im.paste(src.resize((ww,hh)),(z,pad))
 for j,(cap,row) in enumerate([(b,0),(a,1),(b,1)],1):im.paste(cap.crop((x,row*350,x+280,(row+1)*350)).resize((ww,hh)),(z,offsets[j]+pad))
 for j,(cap,row) in enumerate([(b,2),(a,3),(b,3)],4):
  im.paste(cap.crop((x+25,row*350+195,x+255,row*350+335)).resize((ww,lh)),(z,offsets[j]+pad))
 d=ImageDraw.Draw(src);m=np.asarray(Image.open(D/f'base-source-mask-f{f}.png'))>128
 obs=np.array([[np.flatnonzero(m[int(y)]).min(),np.flatnonzero(m[int(y)]).max()+1.]for y in Y])
 for k in (0,1):d.line(list(map(tuple,np.c_[obs[:,k],Y])),fill=(236,59,150),width=2)
 for (_,P,E),col in zip(r,[(0,177,255),(255,148,31),(0,224,119)]):
  q=outline(P,E,f)
  for k in (0,1):d.line(list(map(tuple,np.c_[q[:,k],Y])),fill=col,width=1)
 im.paste(src.crop((20,210,260,336)).resize((ww,oh)),(z,offsets[7]+pad))
im.save(D/(new+'-board.jpg'),quality=94)
out={'scope':'Actual paired source and ordinary GLTFLoader screenshots under identical source cameras, same light clay of three real candidates; independent source support overlay from actual GLB Float32 P/I. No pose fitting; no art pass.', 'candidateGlbSha256':r[-1][0],'threeActualGlbSha256':[x[0]for x in r],'actualFullCaptureSha256':sha(D/(new+'-actual.png')),'boardSha256':sha(D/(new+'-board.jpg')),'oldCaptureOrdinaryRgbExact':bool(np.array_equal(A[:350],B[:350])),'oldCaptureClayRgbExact':bool(np.array_equal(A[700:1050],B[700:1050]))}
(D/(new+'-readback.json')).write_text(json.dumps(out,indent=2)+'\n');print(out)
