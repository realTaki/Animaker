"""Presentation-only fix for three overflowing captions; no new model/render."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json,hashlib
P=Path(__file__).resolve().parent;D=P/'evaluation';p=D/'actual-hrnet-to-gnm.jpg';a=Image.open(p).convert('RGB');before=np.asarray(a).copy();d=ImageDraw.Draw(a);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',13)
t=json.load(open(P/'fit/training-results.json'));mask=np.zeros((a.height,a.width),bool)
for j,role,frame in [(0,'pilot',240),(2,'manju',0),(4,'willow',0)]:
 y=48+j*256+218;d.rectangle((0,y,a.width-1,y+36),fill='white');x=t['roles'][role];m=x['manualTrainingAgainstManual'][0]['maePx'];h=x['hrnetTrainingAgainstManualNotObjective'][0]['maePx'];d.text((5,y+5),f'{role.capitalize()} front training frame {frame} | manual C96 vs source {m:.2f}px | HRNet C96 vs source {h:.2f}px  (source orange = HRNet targets)',font=font,fill='black');mask[y:y+37]=True
q=D/'actual-hrnet-to-gnm-reader.png'
# Existing fixture: do not replace the already delivered image.
if not q.exists():a.save(q,optimize=True)
after=np.asarray(Image.open(q).convert('RGB'));assert np.array_equal(after,np.asarray(a)) and np.array_equal(before[~mask],after[~mask])
r={'scope':'Caption-only reader presentation of frozen actual comparison: shortened three clipped front-row captions. All decoded pixel values outside exact caption rectangles unchanged, no render or fit repetition.','originalFrozenBoardSha256':hashlib.sha256(p.read_bytes()).hexdigest(),'readerBoardSha256':hashlib.sha256(q.read_bytes()).hexdigest(),'readerBytes':q.stat().st_size,'captionRectangles':[[0,48+j*256+218,a.width,48+j*256+218+37]for j in (0,2,4)]}
target=D/'reader-board-receipt.json'
if target.exists():assert json.loads(target.read_text())==r
else:target.write_text(json.dumps(r,indent=2)+'\n')
print(r)
