"""After held exact result: true native source/A/B views and actual pair witnesses, no geometry change."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;E=D/'evaluation';sys.path.insert(0,'${ANIMAKE_PRIOR_SHOULDER_STUDY}');import render
r=json.load(open(E/'result.json'));stock=json.load(open(D/'stock.json'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert stock['screenshotSHA256']==sha(D/'stock.png')
assert all(stock['inputSHA256'][n]==sha(D/f'{n}-native.glb')for n in ['source','A','B'])
labels=['Actual PC 16,704T','Actual native Mobile A','Motion-calibrated W B'];names=['source','A','B'];T=320
f=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',15);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',23)
def header(im,title,sub):
 d=ImageDraw.Draw(im);d.text((8,8),title,font=bold,fill='#14283c');d.text((8,42),sub,font=f,fill='#394b5a');return d
q=np.load(D/'qualification-private.npz');C=q['center'];active=np.load(D/'candidate-private.npz')['active']
# Actual stock capture, source from different author density, A/B exact same actual P/I.
s=Image.open(D/'stock.png').convert('RGB');assert s.size==(4*T,3*T);im=Image.new('RGB',(4*T,3*(T+24)+73),'white');d=header(im,'Actual native hip weight fit: strong incumbent, small gain only','Same 3,500T Mobile geometry/rig; B changes 45 physical weight rows. True PC source and actual stock GLTFLoader.')
for j,k in enumerate(names):
 for i,state in enumerate(['rest','held X+65deg','held Z-35deg','held hip X45/knee X70']):
  x=i*T;y=73+j*(T+24);im.paste(s.crop((x,j*T,x+T,(j+1)*T)),(x,y));d.text((x+4,y+T+3),f'{labels[j]} | {state}',font=f,fill='#14283c')
im.save(D/'actual-native-stock.jpg',quality=95)
# Actual matched physical clay and wire; visually subtle weight-only difference.
T=315;rows=[('rest',0,'clay','Rest clay'),('H1',1,'clay','Native X+65 clay'),('H1',1,'wire','Native X+65 wire'),('H5',0,'clay','Native hip+knee')]
im=Image.new('RGB',(3*T,4*(T+26)+92),'white');d=header(im,'A/B same shape at rest; held motion calibration does not pass','Actual held trajectory .875 to .840mm only; new X+65 strict contacts 19 to 21.')
d.text((8,66),'Actual PC source | authored Mobile A | same Mobile geometry B',font=f,fill='#394b5a')
for j,(state,i,mode,txt)in enumerate(rows):
 for k,name in enumerate(names):
  x=k*T;y=92+j*(T+26);p=Image.open(E/f'{state}-{name}-{i}-{mode}.png').convert('RGB').resize((T,T),Image.Resampling.LANCZOS);im.paste(p,(x,y));d.text((x+4,y+T+3),f'{labels[k]} | {txt}',font=f,fill='#14283c')
im.save(D/'actual-compact-hip.jpg',quality=95)
# Witness real native triangles and local physical surface; project exact pair only,
# highlighted overlays do not assert triangles were visible through other context.
pa=np.load(E/'H1-A-physical.npz');pb=np.load(E/'H1-B-physical.npz');pr=np.load(E/'rest-A-physical.npz');pairs=r['states']['H1']['B']['newExactMobilePairsVsA'];F=pb['F'];assert np.array_equal(F,pa['F'])
diag=[]
for u,v in pairs:
 diag.append({'pair':[u,v],'sourceRestPhysicalVertexIDs':F[[u,v]].tolist(),'actualRestFaceCentersM':pr['P'][F[[u,v]]].mean(1).tolist(),'actualAPlaneFaceCentersM':pa['P'][F[[u,v]]].mean(1).tolist(),'actualBPlaneFaceCentersM':pb['P'][F[[u,v]]].mean(1).tolist(),'actualEditedPhysicalRowsInWitness':[sorted(set(F[z].tolist())&set(active.tolist()))for z in (u,v)],'actualMaxVertexMotionABmm':float(np.linalg.norm(pa['P'][F[[u,v]]]-pb['P'][F[[u,v]]],axis=-1).max()*1000)})
(D/'contact-witness.json').write_text(json.dumps({'resultSHA256':sha(E/'result.json'),'actualExactPairWitnesses':diag,'scope':'Same native indexed Mobile triangle IDs. Actual strict own physical pairs proper crossing, not original source PC topology; source geometry identity preserved. Projected edges are diagnostic, not proof of ordinary-view visibility.'},indent=2)+'\n')
triids=np.unique(np.asarray(pairs));zone=pb['P'][F[triids]].mean((0,1));T=455;im=Image.new('RGB',(3*T,2*(T+30)+76),'white');d=header(im,'Two genuine new Mobile H1 contact witnesses (same native topology)','Blue/orange/red = exact native witness triangles 1148 / 2905 / 2908. Projections show position, not visibility.')
for j,(yaw,pitch)in enumerate([(25,-10),(155,-15)]):
 for k,(z,label)in enumerate([(pr,'Rest A (context)'),(pa,'Actual held A'),(pb,'Actual held B')]):
  p=z['P'];c=zone if k else pr['P'][F[triids]].mean((0,1));p0=p-c;_,cl,wi,*_=render.render(p0,F,yaw,pitch,.095,T);v=np.stack([cl]*3,-1);v[wi<75]=[64,88,105];t=Image.fromarray(v);ed=ImageDraw.Draw(t);pp=render.project(p0,yaw,pitch,.095,T)[0]
  for f0,color in zip(triids,['#1e7bc9','#e77d15','#d82225']):
   p1=[tuple(pp[z,:2])for z in F[f0]];ed.line([*p1,p1[0]],fill=color,width=3)
  x=k*T;y=76+j*(T+30);im.paste(t,(x,y));d.text((x+4,y+T+3),f'{label} | {yaw}/{pitch} deg',font=f,fill='#14283c')
im.save(D/'actual-contact-witness.jpg',quality=95)
for x in D.glob('actual-*.jpg'):print(x.name,sha(x))
print('actual pair witnesses',diag)
