"""Compose same-camera actual physical native renders. No candidate change."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;E=D/'evaluation-new';sys.path.insert(0,'${ANIMAKE_ORIGINAL_QUALIFICATION_ROOT}');import render
r=json.load(open(E/'result.json'));q=json.load(open(D/'atlas-diagnosis.json'));s=json.load(open(D/'stock.json'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert s['screenshotSHA256']==sha(D/'stock.png')
for k,v in s['inputSHA256'].items():assert v==sha(D/('C-atlas.glb' if k=='C' else {'source':'truth-new.glb','context':'context-new.glb'}.get(k,k+'-new.glb')))
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',15);small=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',13);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',23)
names=['source','A','B','C'];labels=['Actual native source','A radial','B free XYZ','C measured sections'];views=['155 / -25 deg','130 / +20 deg','raise +50 deg','adduct -42 deg']
def header(im,title,sub):
 d=ImageDraw.Draw(im);d.text((8,8),title,font=bold,fill='#10283c');d.text((8,42),sub,font=font,fill='#394a58');return d
T=320;s0=Image.open(D/'stock.png').convert('RGB');assert s0.size==(1280,1280)
im=Image.new('RGB',(4*T,4*(T+23)+75),'white');d=header(im,'Actual native skin: fixed 216T candidate budget, same rig and exact two cuffs','Source / A / B / C rows. New rest views and native diagnostic motion, stock GLTFLoader. C is REJECTED.')
for j,k in enumerate(names):
 for i in range(4):
  x=i*T;y=75+j*(T+23);im.paste(s0.crop((x,j*T,x+T,(j+1)*T)),(x,y));d.text((x+4,y+T+3),labels[j]+' | '+views[i],font=font,fill='#213344')
im.save(D/'actual-native-stock-comparison.jpg',quality=94)
T=300;rows=[('rest',2,'context-clay','Held 155/-25 clay'),('rest',3,'context-wire','Held130/+20 wire'),('raise50Full',0,'context-clay','Native raise +50'),('adduct42Full',1,'context-clay','Native adduct -42')]
im=Image.new('RGB',(4*T,4*(T+29)+92),'white');d=header(im,'Measured section atlas improves shape, but fails physical seam and motion','C actual rest RMS0.99mm vs A2.01/B2.89; new held depth1.77mm vs2.43/2.52. C seam 117.8deg, raise adds crossings.')
d.text((8,65),'Actual source | radial A | free XYZ B | measured-section atlas C. Context unchanged. New held views.',font=font,fill='#394a58')
for j,(state,i,mode,label) in enumerate(rows):
 for k,name in enumerate(names):
  a=Image.open(E/f'{name}-{state}-{i}-{mode}.png').convert('RGB').resize((T,T),Image.Resampling.LANCZOS);x=k*T;y=92+j*(T+29);im.paste(a,(x,y));d.text((x+3,y+T+3),labels[k]+' | '+label,font=small,fill='#213344')
im.save(D/'actual-compact-atlas-board.jpg',quality=95)
T=285;rows=[(i,mode)for i in range(5)for mode in ['context-clay','context-wire']]
im=Image.new('RGB',(4*T,len(rows)*(T+22)+72),'white');d=header(im,'All five new fixed held views: actual physical clay and wire','Source / A / B / C. No candidate camera fit. Full original rest context unchanged.')
for j,(i,mode) in enumerate(rows):
 for k,name in enumerate(names):
  tile=Image.open(E/f'{name}-rest-{i}-{mode}.png').convert('RGB').resize((T,T),Image.Resampling.LANCZOS);x=k*T;y=72+j*(T+22);im.paste(tile,(x,y));d.text((x+3,y+T+3),f'{labels[k]} | held{i+1} {mode[8:]}',font=small,fill='#213344')
im.save(D/'actual-all-new-held.jpg',quality=93)
# True folds and contact witnesses on actual isolated patch projections. Not visual visibility claims.
T=360;rows=['rest','raise50Full','adduct42Full'];im=Image.new('RGB',(4*T,3*(T+43)+83),'white');d=header(im,'Actual axillary cuff and first-strip folds in C','Red: actual worst seam edge; blue: actual worst interior edge; orange: native strict self triangle projection.')
for j,state in enumerate(rows):
 for i,k in enumerate(names):
  a=np.load(E/f'{k}-{state}-physical.npz');P,F=a['P'],a['F'];yaw,pitch=(25,-25);_,cl,wi,*_=render.render(P,F,yaw,pitch,.19,T);tile=np.stack([cl]*3,-1);tile[wi<90]=[67,87,107];tile=Image.fromarray(tile);ed=ImageDraw.Draw(tile);p=render.project(P,yaw,pitch,.19,T)[0];z=q['actualAllNativeStates'][state][k];e=z['worstSeams'][0];v=z['worstInternalEdges'][0]
  for item,c in [(e,'#df1818'),(v,'#177ac8')]:ed.line([tuple(p[w,:2]) for w in item['edge']],fill=c,width=4)
  for face in sorted(set(a['selfPairs'].ravel().tolist())):
   xyz=[tuple(p[w,:2]) for w in F[face]];ed.line([*xyz,xyz[0]],fill='#db8313',width=3)
  x=i*T;y=83+j*(T+43);im.paste(tile,(x,y));d.text((x+4,y+T+3),f'{labels[i]} | {state} | self {len(a["selfPairs"])}',font=font,fill='#213344');d.text((x+4,y+T+22),f'max seam {e["turnDeg"]:.1f}, interior {v["turnDeg"]:.1f} deg',font=small,fill='#394a58')
im.save(D/'actual-atlas-fold-witness.jpg',quality=95)
for p in D.glob('actual-*.jpg'):print(p.name,sha(p))
