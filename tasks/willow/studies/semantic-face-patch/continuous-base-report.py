"""Actual standard GLB + true mask pass/actual registered source support.
Historical source masks are not depth ground truth; absent ears are excluded
from broad support ROI. Source camera model fitted only from manual visible
corner tracks. No post-fit per-view registration.
"""
from pathlib import Path
import os
import sys,json,struct,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ['ANIMAKE_WILLOW_STUDY_DIR']) if 'ANIMAKE_WILLOW_STUDY_DIR' in os.environ else BASE/'dist/face-semantic-study';sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
stem=sys.argv[1]if len(sys.argv)>1 else 'continuous-base'
p=D/(stem+'.glb');raw=p.read_bytes();n,_=struct.unpack_from('<II',raw,12);j=json.loads(raw[20:20+n]);off=20+n;size,_=struct.unpack_from('<II',raw,off);buf=raw[off+8:off+8+size]
def arr(i):
 a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];dt=np.dtype({5121:'<u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);c={'SCALAR':1,'VEC3':3}[a['type']]
 return np.ndarray((a['count'],c),dtype=dt,buffer=buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',c*dt.itemsize),dt.itemsize)).copy()
pr=j['meshes'][0]['primitives'][0];P=arr(pr['attributes']['POSITION']);F=arr(pr['indices']).reshape(-1,3);s=json.loads((D/(stem+'-mesh.json')).read_text())[0]
assert np.array_equal(P,np.array(s['P'],np.float32)) and np.array_equal(F,np.array(s['F']))
strict=exact(P.astype(float),F,np.ones(len(F),bool));assert len(strict)==0
im=Image.open(D/(stem+'-actual.png')).convert('RGB');w,h=280,350;frames=[0,50,80,140,190,210]
obs=json.loads((D/'continuous-base-source-observations.json').read_text())
matrix={}
for i,f in enumerate(frames):
 x=i*w;a=np.asarray(im.crop((x,2*h,x+w,3*h))).max(2)>128
 m=np.asarray(Image.open(D/f'base-source-mask-f{f}.png'))>128
 groups={'crown':range(45,163),'jawLower':range(242,282),'neck':range(298,324)}
 if f in (80,190):
  # Actual side profile front contour only; nose and chin visible but moving
  # contour point not a fixed homologous 3D track.
  groups['profileFront']=range(195,284)
 row={}
 for g,ys in groups.items():
  vals=[];signed=[];count=0
  for y in ys:
   u=np.flatnonzero(a[y]);v=np.flatnonzero(m[y])
   if not len(u)or not len(v):continue
   if g=='profileFront':
    z=int(u[0] if f==80 else u[-1])-int(v[0] if f==80 else v[-1]);vals.append(abs(z));signed.append(z)
   else:
    z=[int(u[0])-int(v[0]),int(u[-1])-int(v[-1])];vals.extend(map(abs,z));signed.extend(z)
   count+=1
  row[g]={'rows':count,'MAEpx':float(np.mean(vals)),'P95px':float(np.quantile(vals,.95)),'signedMeanPx':float(np.mean(signed))}
 matrix[f]=row
r={'actualGlbSha256':hashlib.sha256(raw).hexdigest(),'actualPIexact':True,'actualV':len(P),'actualT':len(F),'actualStrictSelf':len(strict),
'actualSourceSilhouetteSupport':matrix,'scope':'Historical manually registered source camera; ears absent and excluded from broad crown/jaw/neck support; source RGB-derived mask not exact skin depth or calibrated scan.'}
(D/(stem+'-readback.json')).write_text(json.dumps(r,indent=2)+'\n')
print(matrix)
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',16);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',22)
o=Image.new('RGB',(6*w,3*h+112),(25,31,42));d=ImageDraw.Draw(o)
d.text((12,6),'Willow | one continuous common carrier before eye/ear/mouth cuts (study)',font=bold,fill='white')
for i,f in enumerate(frames):
 x=i*w;src=Image.open(D/f'source-bare-{f}.jpg').resize((w,h)).convert('RGB')
 yaw=obs['camera'][str(f)]['yaw'];d.text((x+8,32),f'f{f} / estimated {yaw:+.1f}°',font=font,fill='#c2d3e6')
 o.paste(src,(x,53));o.paste(im.crop((x,0,x+w,h)),(x,53+h+22))
 c=np.asarray(im.crop((x,3*h,x+w,4*h)));aa=np.maximum(c[:,:,1],c[:,:,2]).astype(float)/255*.86
 comp=np.uint8(np.asarray(src)*(1-aa[:,:,None])+np.array([0,145,205])*aa[:,:,None]);o.paste(Image.fromarray(comp),(x,53+2*(h+22)))
d.text((12,53+h+2),'Actual ordinary GLB physical smooth vertex normals — no eye pads / no ear yet',font=font,fill='white')
d.text((12,53+2*h+24),'Actual depth-visible low carrier edges over same source registration (no view-specific shape change)',font=font,fill='white')
o.save(D/(stem+'-source-actual-wire.jpg'),quality=92)
