"""Check actual exported physical P/N/I and create the registered diagnostic."""
from pathlib import Path
import os
import json,struct,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(os.environ['ANIMAKE_WILLOW_STUDY_DIR']) if 'ANIMAKE_WILLOW_STUDY_DIR' in os.environ else Path(__file__).resolve().parents[4]/'dist/face-semantic-study';S='continuous-eyes-extracted';W=280;H=350;F=[0,50,80,140,190,210]
raw=(D/(S+'.glb')).read_bytes();l,_=struct.unpack_from('<II',raw,12);g=json.loads(raw[20:20+l]);off=20+l;n,_=struct.unpack_from('<II',raw,off);buf=raw[off+8:off+8+n];parts=json.loads((D/(S+'-mesh.json')).read_text())
def arr(i):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt=np.dtype({5121:'<u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);c={'SCALAR':1,'VEC3':3}[a['type']]
 return np.ndarray((a['count'],c),dtype=dt,buffer=buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',c*dt.itemsize),dt.itemsize)).copy()
assert len(g['meshes'])==len(parts)==3
for m,p in zip(g['meshes'],parts):
 q=m['primitives'][0]
 for a,b in [('POSITION','P'),('NORMAL','N')]:assert np.array_equal(arr(q['attributes'][a]),np.asarray(p[b],np.float32)),(a,m['name'])
 assert np.array_equal(arr(q['indices']).reshape(-1,3),p['F'])
im=Image.open(D/(S+'-actual.png')).convert('RGB');assert im.size==(1680,1400)and np.asarray(im).std()>10
assert np.asarray(im.crop((0,0,280,350))).std()>10
canvas=Image.new('RGB',(1680,5*350+150),(25,31,42));d=ImageDraw.Draw(canvas);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',21)
labels=['Source original bare study (approximate camera)','Actual separate conformal optical regions — no iris yet','Actual same physical skin + both eye regions, uniform clay','Actual physical skin apertures, optical regions hidden only for diagnostic','Actual depth-visible triangle edges on registered source']
for j,a in enumerate(labels):d.text((10,6+j*380),a,font=bold,fill='white')
for i,f in enumerate(F):
 x=i*W;src=Image.open(D/f'source-bare-{f}.jpg').resize((W,H)).convert('RGB');canvas.paste(src,(x,30))
 for r in range(3):canvas.paste(im.crop((x,r*H,x+W,(r+1)*H)),(x,(r+1)*380+30))
 c=np.asarray(im.crop((x,3*H,x+W,4*H)));aa=np.maximum(c[:,:,1],c[:,:,2]).astype(float)/255*.8
 comp=np.uint8(np.asarray(src)*(1-aa[:,:,None])+np.array([0,145,205])*aa[:,:,None]);canvas.paste(Image.fromarray(comp),(x,4*380+30))
canvas.save(D/(S+'-source-actual-wire.jpg'),quality=92)
r={'actualGlbSha256':hashlib.sha256(raw).hexdigest(),'actualAllThreePNIExact':True,'actualImageSha256':hashlib.sha256((D/(S+'-actual.png')).read_bytes()).hexdigest(),'boardSha256':hashlib.sha256((D/(S+'-source-actual-wire.jpg')).read_bytes()).hexdigest()}
(D/(S+'-readback.json')).write_text(json.dumps(r,indent=2)+'\n');print(r)
