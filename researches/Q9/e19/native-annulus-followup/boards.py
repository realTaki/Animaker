"""Actual stock and independent true geometry figure composition, no new fit."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;E=D/'evaluation';sys.path.insert(0,'${ANIMAKE_ORIGINAL_QUALIFICATION_ROOT}');import render
r=json.load(open(E/'result.json'));q=json.load(open(D/'native-fold-diagnosis.json'));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',24)
assets=['source','A','B'];labels=['Actual native source','A radial / same native rig','B non-axis / same native rig']
s=Image.open(D/'stock.png').convert('RGB');assert s.size==(1440,1080)
cols=['Held rest 160°/+20°','Held rest 65°/−20°','Native shoulder raise +35°','Native shoulder adduct −55°']
out=Image.new('RGB',(1440,3*(360+27)+88),'white');d=ImageDraw.Draw(out)
d.text((8,8),'Actual Akane shoulder annulus: same 216 triangles, exact 25↔11 cuffs',font=bold,fill='#152336')
d.text((8,38),'A/B source-relative shape and motion gates fail; B improves seam but worsens held shape and internal folds.',font=font,fill='#25384b')
for j,k in enumerate(assets):
 for i in range(4):
  x=i*360;y=76+j*387;out.paste(s.crop((x,j*360,x+360,(j+1)*360)),(x,y))
  d.text((x+4,y+362),labels[j]+' | '+cols[i],font=font,fill='#1b2634')
out.save(D/'actual-native-stock-comparison.jpg',quality=94)
# Held context clay/wire same five genuine source/candidate cameras.
T=310;im=Image.new('RGB',(5*T,6*(T+25)+78),'white');dr=ImageDraw.Draw(im)
dr.text((8,6),'Actual held source / radial / non-axis: viewpoint-matched physical clay and wire',font=bold,fill='#152336')
dr.text((8,37),'Full original rest context retained; no motion or silhouette registration to candidate.',font=font,fill='#30415a')
for j,k in enumerate(assets):
 for m,mode in enumerate(('context-clay','context-wire')):
  for i in range(5):
   a=Image.open(E/f'{k}-rest-{i}-{mode}.png').convert('RGB').resize((T,T),Image.Resampling.LANCZOS);y=78+(j*2+m)*(T+25);im.paste(a,(i*T,y));dr.text((i*T+3,y+T+3),f'{labels[j]} | held {i+1} {mode[8:]}',font=font,fill='#152336')
im.save(D/'actual-held-clay-wire.jpg',quality=93)
# Actual pose source/candidate full context, two physical held cameras. Source/protected finite context, not whole-body validation.
T=320;im=Image.new('RGB',(6*T,3*(T+27)+82),'white');dr=ImageDraw.Draw(im)
dr.text((8,6),'Actual native shoulder motion: ground-truth mesh / radial / non-axis',font=bold,fill='#152336')
dr.text((8,38),'Native diagnosis, not captured human motion; 231 original invalid far-hand faces excluded from posed context.',font=font,fill='#30415a')
pose=['raiseFull','adductHalf','adductFull']
for j,state in enumerate(pose):
 for a,k in enumerate(assets):
  for i in range(2):
   mode='context-clay'if i==0 else 'context-wire';p=Image.open(E/f'{k}-{state}-1-{mode}.png').convert('RGB').resize((T,T),Image.Resampling.LANCZOS);x=(a*2+i)*T;y=82+j*(T+27);im.paste(p,(x,y));dr.text((x+3,y+T+3),f'{state} {k} {mode[8:]}',font=font,fill='#152336')
im.save(D/'actual-native-pose-clay-wire.jpg',quality=93)
# Isolated actual patch diagnostic with exact bad edge / contact-pair face projections.
# Screen projections of a physical witness are NOT a claim that it is visible in full context.
T=440;im=Image.new('RGB',(3*T,3*(T+45)+72),'white');dr=ImageDraw.Draw(im)
dr.text((8,6),'Physical fold moved into the underarm first/second bands',font=bold,fill='#152336')
dr.text((8,38),'Actual indexed isolated patch; red=worst internal edge; orange=actual strict self-pair triangle projections.',font=font,fill='#30415a')
for j,state in enumerate(('rest','adductHalf','adductFull')):
 for i,k in enumerate(assets):
  p=np.load(E/f'{k}-{state}-physical.npz');P,F=p['P'],p['F'];yaw,pitch=(20,-65);_,cl,wi,_,_,_=render.render(P,F,yaw,pitch,.20,T)
  a=np.stack([cl]*3,-1);a[wi<90]=[47,91,126];tile=Image.fromarray(a);dt=ImageDraw.Draw(tile);pp=render.project(P,yaw,pitch,.20,T)[0]
  z=q['actualAll5NativeStateWorstEdgesAndCrossings'][state][k];e=z['actualWorstEdges'][0];dt.line([tuple(pp[v,:2])for v in e['edgeRawIDs']],fill='#f22e30',width=4)
  for face in sorted(set(p['selfPairs'].ravel().tolist())):
   xyz=[tuple(pp[v,:2])for v in F[face]];dt.line([*xyz,xyz[0]],fill='#ed9a24',width=2)
  x=i*T;y=72+j*(T+45);im.paste(tile,(x,y));dr.text((x+3,y+T+3),f'{state} {k} | max internal {e["turnDeg"]:.1f}° | self {len(p["selfPairs"])}',font=font,fill='#152336')
  if k!='source':dr.text((x+4,y+T+24),f'raw edge {e["edgeRawIDs"]} | ring {e["actualRings"]}',font=font,fill='#415266')
im.save(D/'actual-fold-witness-board.jpg',quality=95)
# Compact user reader: source, A, B in each column, actual strongest rest/relevant pose.
T=325;im=Image.new('RGB',(3*T,3*(T+30)+97),'white');dr=ImageDraw.Draw(im)
dr.text((8,7),'Same native shoulder region: radial vs non-axis fit',font=bold,fill='#152336')
dr.text((8,40),'B training .571 mm / rest seam10.5°, but underarm folds & held quality fail.',font=font,fill='#30415a')
dr.text((8,64),'Source left | radial A middle | non-axis B right; equal216T',font=font,fill='#30415a')
for j,(state,iv,mode) in enumerate([('rest',2,'context-clay'),('rest',3,'context-wire'),('adductFull',1,'context-clay')]):
 for i,k in enumerate(assets):
  tile=Image.open(E/f'{k}-{state}-{iv}-{mode}.png').convert('RGB').resize((T,T),Image.Resampling.LANCZOS);x=i*T;y=97+j*(T+30);im.paste(tile,(x,y));dr.text((x+4,y+T+3),f'{k} | {state} {mode[8:]}',font=font,fill='#152336')
im.save(D/'actual-compact-shoulder-board.jpg',quality=95)
for p in D.glob('*board.jpg'):print(p.name,sha(p))
