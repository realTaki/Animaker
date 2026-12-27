import json,sys,base64,hashlib,io,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright
sys.path.insert(0,__import__('os').environ['ANIMAKER_QA_DIR']);from geometry_receipt import geometry_receipt,verify_geometry_receipt
D=Path(__import__('os').environ['MANJU_E3_WORKDIR']).resolve();B=D/'rear85-final-audit';A=json.load(open(B/'mesh-audit-input.json'));H=json.load(open(B/'head-geometry.json'));Q=json.load(open(D/'hair-lock0-continuous-ablation.json'));C=json.load(open(D/'hair-coverage34/hair-cameras.json'));p=C['common_pose'];cams={q['frame']:q for q in C['fit']+C['holdout']};old=A['P'];new=old.copy();new[45]=Q['positions']
def rec(P):return geometry_receipt([dict(name=n,positions=np.asarray(v,np.float32).ravel().tolist(),indices=np.asarray(f).ravel().tolist())for n,v,f in [('HEAD',H['vertices'],H['faces'])]+list(zip(A['names'],P,A['F']))])
R0,R1=rec(old),rec(new);assert R0['sha256']=='86966e25921b167be33551a63b582284995fd67d930c7533af1c7ba7724f6319'
frames=[60,192,204,198];images={}
with sync_playwright() as w:
 b=w.chromium.launch(executable_path=__import__('os').environ['MANJU_E3_CHROMIUM'],headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']);tab=b.new_page(viewport={'width':540,'height':540});tab.goto((D/'hair-lock0-ablation-viewer.html').as_uri(),timeout=150000);tab.wait_for_function('!!window.ablation');asset=D/'rear85-final-portable/semantic-rig.glb';r=tab.evaluate('(a)=>ablation.load(a)',dict(glb=base64.b64encode(asset.read_bytes()).decode(),positions=np.asarray(new[45]).ravel().tolist(),names=A['names'],expectedOld=R0,expectedNew=R1));verify_geometry_receipt(R0,r['old']);verify_geometry_receipt(R1,r['candidate']);r['oldGLB']=hashlib.sha256(asset.read_bytes()).hexdigest()
 for f in frames:
  q=cams[f];images[f]=[]
  for use in [False,True]:
   data=base64.b64decode(tab.evaluate('(a)=>ablation.draw(...a)',[use,p['roll_deg'],p['pitch_deg'],p['scale'],q['yaw_deg'],*q['offset'],520,2.5,-.42]).split(',')[1]);images[f].append(Image.open(io.BytesIO(data)).convert('RGB'))
 b.close()
json.dump(r,open(D/'hair-lock0-ablation-actual-receipt.json','w'),indent=1)
W=260;H=250;T=50;G=250;board=Image.new('RGB',(W*4,H*3+T+G),'white');d=ImageDraw.Draw(board);font=lambda x:ImageFont.truetype('DejaVuSans.ttf',x)
d.text((6,4),'R85 lock0 actual source / physical ordinary GLB / rejected smooth fixed lock candidate (decorations hidden in both renders)',font=font(15),fill='black')
d.text((6,23),'Rejected: +1041 strict new pairs incl. 158 cloth; unchanged other physical geometry. Not a visual acceptance or full model export.',font=font(13),fill='#9b201f')
box=(180,210,440,460)
for i,f in enumerate(frames):
 q=cams[f];d.text((i*W+4,37),f'f{f} {q["split"]} {q["yaw_deg"]:.0f}°',font=font(12),fill='black')
 raw=Image.open(D/f'long-lock-shape84b-probe/raw-{f}.png').convert('RGB')
 for j,im in enumerate([raw,*images[f]]):board.paste(im.crop(box),(W*i,T+H*j))
# direct centerline turn values across actual ring IDs; old/new no image substitute.
x0,y0=60,T+3*H+25;x1,y1=W*4-25,T+3*H+G-36
d.line((x0,y1,x1,y1),fill='#606060',width=1);d.line((x0,y0,x0,y1),fill='#606060',width=1)
n=len(Q['oldTurn']);sx=lambda j:x0+(j-1)/(n-1)*(x1-x0);sy=lambda q:y1-q/100*(y1-y0)
for k in [0,20,40,60,80,100]:d.line((x0,sy(k),x1,sy(k)),fill='#dddddd',width=1);d.text((5,sy(k)-5),f'{k}°',font=font(12),fill='#555')
for j in range(5,n+1,5):d.text((sx(j)-6,y1+4),str(j),font=font(12),fill='#555')
st=json.load(open(D/'hair-r85-stage-trace.json'))['rows']
for name,col in [('raw-shared-sweep','#258d56'),('posterior-clamped','#e09514'),('final','#3056a0')]:
 r0=next(x for x in st if x['name']=='rear mantle lock 0'and x['tag']==name);c=np.asarray(r0['center']);v=np.diff(c,axis=0);u=v/np.linalg.norm(v,axis=1)[:,None];a=np.degrees(np.arccos(np.clip((u[1:]*u[:-1]).sum(1),-1,1)));d.line([(sx(j+1),sy(v))for j,v in enumerate(a)],fill=col,width=2)
d.line([(sx(j+1),sy(v))for j,v in enumerate(Q['newTurn'])],fill='#c33138',width=2)
d.text((x0,y0-19),'Actual ring turn: green raw • ochre posterior clamp • blue R85 • red rejected candidate; fixed support 20–33',font=font(14),fill='black')
d.line((sx(27),y0,sx(27),y1),fill='#e7a200',width=1);d.text((sx(27)+3,sy(65)),'body station 27: 27.28° → 23.72°',font=font(12),fill='#a05500')
board.save(D/'hair-lock0-ablation-actual-source-curvature.jpg',quality=92);print(r)
