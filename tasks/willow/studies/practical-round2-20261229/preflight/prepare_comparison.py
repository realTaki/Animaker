from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
D=Path(__file__).resolve().parents[1];R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'))
g=json.loads((D/'preflight/source-gauge.json').read_text());cfg=json.loads((D/'preflight/camera.json').read_text());tw,th=cfg['tw'],cfg['th'];font=lambda n:ImageFont.load_default(size=n)
ref=Image.open(R/'tasks/willow/inputs/views/body/full-body-four-view.png').convert('RGB').resize((1350,900),Image.Resampling.LANCZOS)
def full_source(j):
 left,right,x,y,crown=g['body_sheet']['anchor_rows'][j]
 scale=1.70*(th/1.9)/(y-crown);ground=th/2+.90*th/1.9
 A=(1/scale,0,x-left-tw/2/scale,0,1/scale,y-ground/scale)
 return ref.crop((left,0,right,900)).transform((tw,th),Image.Transform.AFFINE,A,Image.Resampling.BICUBIC,fillcolor=(247,244,238))
def head_source(yaw):
 a=g['head_sheet'][str(yaw)];im=Image.open(D/'source'/f'sheet-head-{yaw:03}.png').convert('RGB')
 # Exclude caption rows, which are not source geometry.
 im=im.crop((0,0,im.width,394 if yaw==0 else 380 if yaw in [180,315,270] else 393))
 mpp=a['scale_m_per_px'];scale=th/.76*mpp
 center_y=1.45
 A=(1/scale,0,a['x0_px']-tw/2/scale,0,1/scale,a['y_anchor_px']+(a['anchor_world_y_m']-center_y)/mpp-th/2/scale)
 return im.transform((tw,th),Image.Transform.AFFINE,A,Image.Resampling.BICUBIC,fillcolor=(247,244,238))
old=Image.open(D/'preflight/old-stock.png').convert('RGB')
yaws=[0,315,270,180]
S=[[full_source(j) for j in range(4)],[head_source(y) for y in yaws]]
# Save exact registered inputs usable for later comparable evaluation.
for i,row in enumerate(S):
 for j,img in enumerate(row):img.save(D/'source'/f'registered-{"full" if i==0 else "head"}-{yaws[j]:03}.png')
labels=['Primary full-body reference, fixed nominal cameras','Prior qualified body/cloth + old hair (59,520T)','Primary head-with-hair illustrations (upper-to-shoulder only)','Prior same-camera stock head/hair']
rows=[S[0],[old.crop((j*tw,0,(j+1)*tw,th)) for j in range(4)],S[1],[old.crop((j*tw,th,(j+1)*tw,2*th)) for j in range(4)]]
board=Image.new('RGB',(tw*4,64+4*(th+30)),(247,244,238));dr=ImageDraw.Draw(board)
dr.text((10,6),'Willow | pre-trial source and prior model',font=font(24),fill=(31,48,61));dr.text((10,36),'Existing body/cloth baseline scoped only; old hair scheduled for complete measured rebuild.',font=font(14),fill=(31,48,61))
for i,(lab,ts) in enumerate(zip(labels,rows)):
 y=64+i*(th+30);dr.text((10,y+7),lab,font=font(15),fill=(31,48,61))
 for j,img in enumerate(ts):board.paste(img,(j*tw,y+30))
board.save(D/'preflight/source-old-comparison.jpg',quality=91,subsampling=0)
