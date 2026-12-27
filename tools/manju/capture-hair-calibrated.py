"""Render actual R32 hair at independent source-face calibrated cameras.
Only reliable same-side face observations are included. Back/other-side
are not scored or substituted from the separate creator-result video.
"""
import argparse,json,base64,os,sys,hashlib,struct
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('camera',type=Path);p.add_argument('out',type=Path);p.add_argument('--expected-audit',type=Path);p.add_argument('--variant');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'base/fitting'));from multiview import decode_local_video
D=json.load(open(a.camera));pose=D['common_pose'];V=D['fit']+D['holdout'];cfg=D['config'];size=520;span=1.65;vertical=0;H=cfg['head_height_px'];cx,cy=cfg['image_center'];step=span*H/size;left=cx-span*H/2;top=cy-span*H/2
def raw(n):return Image.fromarray(frames[n]).transform((size,size),Image.Transform.AFFINE,(step,0,left,0,step,top),Image.Resampling.BICUBIC,fillcolor=(237,232,226))
with sync_playwright() as w:
 b=w.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']);p=b.new_page();p.goto((root/'dist/manju/hair-calibrated.html').as_uri(),timeout=180000);p.wait_for_function('!!window.hairCalibrated',timeout=180000)
 receipt=p.evaluate('hairCalibrated.geometryReceipt()')
 if a.variant and receipt['variant']!=a.variant:raise RuntimeError('Rendered unexpected source variant')
 if a.expected_audit:
  H=json.loads((a.expected_audit/'head-geometry.json').read_text());J=json.loads((a.expected_audit/'mesh-audit-input.json').read_text());digest=hashlib.sha256();nb=0
  for name,v,f in [('HEAD',H['vertices'],H['faces'])]+list(zip(J['names'],J['P'],J['F'])):
   n=name.encode();v=np.asarray(v,dtype='<f4').reshape(-1);f=np.asarray(f,dtype='<u4').reshape(-1);q=struct.pack('<III',len(n),len(v),len(f))+n+v.tobytes()+f.tobytes();digest.update(q);nb+=len(q)
  if receipt['sha256']!=digest.hexdigest() or receipt['bytes']!=nb or receipt['meshCount']!=len(J['names'])+1:raise RuntimeError(f'Rendered geometry receipt mismatch: {receipt} != {digest.hexdigest()}')
  receipt['actual_audit_geometry_verified']=True
 receipt['html_sha256']=hashlib.sha256((root/'dist/manju/hair-calibrated.html').read_bytes()).hexdigest()
 (a.out/'render-geometry-receipt.json').write_text(json.dumps(receipt,indent=2))
 frames=decode_local_video(a.video,720,1280)
 guide=p.evaluate('hairCalibrated.guidePoints()');(a.out/'actual-guide-endpoints.json').write_text(json.dumps(guide,indent=2))
 for v in V:
  n=v['frame'];raw(n).save(a.out/f'raw-{n}.png')
  for ids in [False,True]:
   z=p.evaluate('(x)=>hairCalibrated.draw(...x)',[pose['roll_deg'],pose['pitch_deg'],pose['scale'],v['yaw_deg'],*v['offset'],size,span,vertical,ids]);(a.out/f'{"id" if ids else "model"}-{n}.png').write_bytes(base64.b64decode(z['png'].split(',')[1]))
   if ids:(a.out/'palette.json').write_text(json.dumps(z['palette']))
 b.close()
def skin(im):
 r,g,b=np.asarray(im.convert('RGB')).astype(int).transpose(2,0,1);return (r>180)&(g>118)&(g>b+4)&(r-g>9)&(r-b>14)
records=[];W=236;HH=220;font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
crop=(round((235-left)/step),round((132-top)/step),round((475-left)/step),round((355-top)/step))
for group in ['fit','holdout']:
 vs=D[group];out=Image.new('RGB',((W+8)*len(vs)+12,3*(HH+28)+65),'#f6f2ef');dr=ImageDraw.Draw(out)
 dr.text((8,8),group.upper()+' / actual face-calibrated hair views',font=font(21),fill='#302f40');dr.text((8,34),'Source facial landmarks calibrate camera; no opposite source is inferred',font=font(13),fill='#625b68')
 for i,v in enumerate(vs):
  n=v['frame'];r=raw(n);m=Image.open(a.out/f'model-{n}.png').convert('RGB');s=skin(r);p=skin(m)
  # Original image region y170..220 above near iris; the camera alignment,
  # actual mesh skin and color masks are all retained. This measures
  # visible skin aperture under bangs, not projected hair texture truth.
  roi=np.zeros(s.shape,bool);roi[round((170-top)/step):round((220-top)/step),round((270-left)/step):round((448-left)/step)]=True
  A=s&roi;B=p&roi;union=(A|B).sum();jacc=(A&B).sum()/max(1,union)
  records.append({'frame':n,'group':group,'yaw_deg':v['yaw_deg'],'visible_forehead_skin_iou':float(jacc),'source_pixels':int(A.sum()),'model_pixels':int(B.sum())})
  o=np.asarray(r).astype(float)*.38+255*.62;o[A]*=.25;o[A]+=np.array([199,44,131])*.75;o[B]*=.25;o[B]+=np.array([0,144,169])*.75;ims=[r,m,Image.fromarray(np.uint8(np.clip(o,0,255)))]
  x=8+i*(W+8);dr.text((x,52),f'#{n} / {v["yaw_deg"]:.1f}°',font=font(13),fill='#625b68')
  for j,im in enumerate(ims):
   y=69+j*(HH+28);q=im.crop(crop).resize((W,HH),Image.Resampling.LANCZOS);out.paste(q,(x,y));dr.text((x,y+HH+2),['raw source','actual fixed 3D','skin gap magenta / cyan'][j],font=font(12),fill='#625b68')
 out.save(a.out/f'{group}-hair-face-anchors.jpg',quality=93)
(a.out/'metrics.json').write_text(json.dumps(records,indent=2));print(json.dumps(records,indent=2))
