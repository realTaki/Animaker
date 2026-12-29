"""Check exact ordinary native glTF loading and assemble fixed same-camera stock board; no fit/render."""
from pathlib import Path
import sys,json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();canon=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
exp=json.load(open(D/'export-result.json'));cfg=json.load(open(D/'config.json'));keys='source A B C'.split();got={k:json.load(open(D/f'{k}-consumer.png.json')) for k in keys};images={k:Image.open(D/f'{k}-consumer.png').convert('RGB') for k in keys}
b=got['source'];assert b['sha']==cfg['sourceSHA'];assert b['hairV']==31088 and b['hairT']==55456 and b['skinJoints']==158 and len(b['allClips'])==29
fields=['hairV','hairT','geometry','materialName','materialMapSize','textureChannel','skinJoints','allClips','meshCount','motion','cameras'];assert b['textureChannel']==1 and b['materialMapSize']==[2048,2048]
assert b['motion'][0]['world']==b['motion'][2]['world'] and b['motion'][0]['world']!=b['motion'][1]['world']
for k in keys:
 v=got[k];assert v['sha']==(cfg['sourceSHA']if k=='source'else exp['arms'][k]['nativeGLBSHA'])
 assert all(v[f]==b[f]for f in fields),k
 assert sha(D/f'{k}-consumer.png')==v['actualPNG'];assert images[k].size==(2048,1024) and np.asarray(images[k]).std()>5,k
# Exact cameras from the fixed eight-view ordinary consumer config.
c=json.load(open(D/'stock-protocol.json'))['held_views'];assert [[r['yaw'],r['pitch']]for r in b['cameras']]==c['yaw_pitch_deg']+c['closeup_yaw_pitch_deg']
font=ImageFont.load_default(18);title=ImageFont.load_default(24);small=ImageFont.load_default(15)
S=300;pad=10;W=4*(S+pad)+pad;H=2*(S+36)+128;board=Image.new('RGB',(W,H),(244,241,234));draw=ImageDraw.Draw(board);draw.text((pad,8),'Actual stock glTF viewer | same native role, fixed geometry',fill=(38,48,58),font=title);draw.text((pad,42),'Ordinary native materials + fixed key light; intrinsic RGB scored separately. Two added held cameras.',fill=(52,64,74),font=small)
labels={'source':'Original native','A':'A front-only','B':'B facing-only','C':'C owner/depth'}
for row,(col,ang) in enumerate([(2,'42°, +6°'),(3,'318°, -6°')]):
 y=69+row*(S+36)
 for i,k in enumerate(keys):
  x=pad+i*(S+pad);draw.text((x,y),labels[k]+' | '+ang,fill=(34,44,53),font=font)
  board.paste(images[k].crop((col*512,512,(col+1)*512,1024)).resize((S,S),Image.Resampling.LANCZOS),(x,y+27))
draw.text((pad,H-42),'34 native meshes, 158 skin joints, 29 animation clips, 31,088 hair vertices / 55,456 hair triangles.',fill=(52,64,74),font=small)
draw.text((pad,H-21),'Loaded P/N/UV/skin/index hashes and actual native Idle_Loop motion samples identical in all four.',fill=(52,64,74),font=small)
board.save(D/'actual-stock-board.jpg',quality=95,subsampling=0)
out={'scope':'Actual ordinary GLTFLoader/Three.js native scene and fixed PBR light consumer; distinct from intrinsic held score; same eight held cameras at512px. Exact source/candidates loaded, native complete data preserved by byte export; sampled actual Idle_Loop motion exact, not hair-bone dynamics or whole model art.','allReadbackExact':True,'hairV':b['hairV'],'hairT':b['hairT'],'meshCount':b['meshCount'],'skinJoints':b['skinJoints'],'clipCount':len(b['allClips']),'materialMapSize':b['materialMapSize'],'textureChannel':b['textureChannel'],'exactReadbackFields':fields,'nativeGeometrySHA':b['geometry'],'actualMotionSampleSHA':canon(b['motion']),'actualMotionChangedThenReset':True,'actualCameraSHA':canon(b['cameras']),'allClipsSHA':canon(b['allClips']),'actualBoardSHA':sha(D/'actual-stock-board.jpg'),'actualConsumer':{k:{'loadedModelSHA':got[k]['sha'],'captureSHA':got[k]['actualPNG'],'receiptSHA':sha(D/f'{k}-consumer.png.json')}for k in keys}}
(D/'stock-readback-summary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2))
