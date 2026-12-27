"""Actual source training observation capture only, no held views."""
from pathlib import Path
import sys,numpy as np,json
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;sys.path.insert(0,str(D.parent/'q3-real-v1'))
from raster import private_local
from photometry import SIZE,SC,TRAIN,camera,render,color
P,F=private_local(D.parent/'private-tail-source.npz');board=Image.new('RGB',(7*240,600),'white');d=ImageDraw.Draw(board);font=ImageFont.truetype('DejaVuSans.ttf',15)
for i,ang in enumerate(TRAIN):
 m,z,n=render(P,F,camera(*ang));Image.fromarray(m.astype(np.uint8)*255).save(D/f'train/mask-{i:02}.png');rgb=Image.fromarray(color(m,n,[-.45,.65,.85]));rgb.save(D/f'train/rgb-{i:02}.png')
 # common horizontal crop for readable training-only views
 d.text((i*240+5,5),f'Training {ang[0]}°',font=font,fill='black');board.paste(rgb.crop((160,0,400,560)),(i*240,30))
board.save(D/'preflight/actual-training-board-private.jpg',quality=93)
(D/'train/cameras.json').write_text(json.dumps(dict(size=SIZE,scale=SC,angles=TRAIN,cameras=[camera(*a).tolist()for a in TRAIN],scope='actual isolated full tail; training masks and actual neutral RGB, known cameras'),indent=1))
