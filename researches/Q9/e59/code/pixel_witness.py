"""Actual previously saved held PNG crops, no geometry or new renderer."""
from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;R=D/'evaluated';src=R/'private-rgb';v=json.loads((R/'evaluation.json').read_text())
font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
n=205;out=Image.new('RGB',(3*(n+8)+18,68+4*(n+40)),'#edf1f6');d=ImageDraw.Draw(out);d.text((9,8),'Actual source hairpin OFF residual — nearest-neighbor pixel crops',font=font(20),fill='#24394c')
for j,z in enumerate(('A authored stow','B inactive display','exact differing pixels')):d.text((9+j*(n+8),42),z,font=font(15),fill='#24394c')
rows=[]
for i,y in enumerate((0,-30,30,-75)):
 a=np.asarray(Image.open(src/f'hairpin_off-local-{y:+d}-A.png').convert('RGB'));b=np.asarray(Image.open(src/f'hairpin_off-local-{y:+d}-B.png').convert('RGB'))
 diff=np.any(a!=b,axis=2);pos=np.argwhere(diff);assert len(pos)==v['cases']['hairpin_off']['actualCameraViews'][f'local_{y:+d}']['AOffVsBOff']['ordinaryRGBMismatchPixels']
 mid=np.rint((pos.min(0)+pos.max(0))/2).astype(int);yy,xx=map(int,mid);y0,y1=yy-13,yy+14;x0,x1=xx-13,xx+14;z=np.full_like(a,248);z[diff]=[224,25,37]
 row=68+i*(n+40);d.text((9,row),f'{y:+d}° | {len(pos)} true differing pixels, crop x{x0}..{x1-1}, y{y0}..{y1-1}',font=font(15),fill='#24394c')
 for j,x in enumerate((a,b,z)):out.paste(Image.fromarray(x[y0:y1,x0:x1]).resize((n,n),Image.Resampling.NEAREST),(9+j*(n+8),row+25))
 rows.append({'yaw':y,'actualPixelDifferenceCount':len(pos),'actualOffPixelCoordinatesYX':pos.tolist(),'cropXYXYExclusive':[x0,y0,x1,y1],'AOriginalHeldPNG_SHA':hashlib.sha256((src/f'hairpin_off-local-{y:+d}-A.png').read_bytes()).hexdigest(),'BOriginalHeldPNG_SHA':hashlib.sha256((src/f'hairpin_off-local-{y:+d}-B.png').read_bytes()).hexdigest()})
f=R/'actual-hairpin-residual-witness.jpg';out.save(f,quality=95)
(R/'pixel-witness.json').write_text(json.dumps({'actualSavedHeldPNGOnly':True,'cases':rows,'boardSHA':hashlib.sha256(f.read_bytes()).hexdigest(),'sourceEvaluationSHA':hashlib.sha256((R/'evaluation.json').read_bytes()).hexdigest()},indent=2)+'\n')
print(hashlib.sha256(f.read_bytes()).hexdigest())
