"""Actual combined current Willow bare-head WIP standard GLB readback, same
source pixels/estimated camera, ordinary and physical clay, and source
comparison. Exact old jaw capture equality is independent of new ear shape."""
import os
from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(Path(__file__).resolve().parents[4]/'dist/face-semantic-study')));stem='continuous-head-current-wip';F=[0,50,80,140,190,210]
cur=Image.open(D/(stem+'-actual.png')).convert('RGB');prior=Image.open(D/'continuous-jaw-coupled-actual.png').convert('RGB');a=np.asarray(cur);b=np.asarray(prior)
assert a.shape==b.shape==(1400,1680,3)
ordinaryExact=bool(np.array_equal(a[:350],b[350:700]));clayExact=bool(np.array_equal(a[700:1050],b[1050:1400]));assert ordinaryExact and clayExact
o=Image.new('RGB',(1680,3*380),(25,32,46));d=ImageDraw.Draw(o);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',20)
for j,t in enumerate(['Historical source • estimated fixed cameras, not a true 3D scan','Current actual bare-head WIP: coupled jaw/neck + physical ear relief (ordinary stock glTF)','Actual same geometry, physical clay only • artistic work still incomplete']):d.text((10,j*380+4),t,font=font,fill='white')
for i,f in enumerate(F):
 x=i*280;o.paste(Image.open(D/f'source-bare-{f}.jpg').resize((280,350)),(x,30))
 o.paste(cur.crop((x,350,(i+1)*280,700)),(x,410));o.paste(cur.crop((x,1050,(i+1)*280,1400)),(x,790))
o.save(D/(stem+'-board.jpg'),quality=94)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r={'scope':'Ordinary actual standard glTF six source cameras, physically merged separate jaw and ear proposals. Exact matched previous jaw ordinary and clay frame pixels across independent capture, new current geometry ordinary and clay. No head+hair visual acceptance, still WIP.',
'actualCombinedGlbSha256':sha(D/(stem+'.glb')),'actualPreviousJawGlbSha256':sha(D/'continuous-jaw-coupled.glb'),'actualCaptureSha256':sha(D/(stem+'-actual.png')),'actualBoardSha256':sha(D/(stem+'-board.jpg')),'previousJawOrdinaryRgbExactlyEqual':ordinaryExact,'previousJawClayRgbExactlyEqual':clayExact}
(D/(stem+'-readback.json')).write_text(json.dumps(r,indent=2)+'\n');print(r)
