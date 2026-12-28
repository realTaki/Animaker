"""Initial four actual RGB and visible true component-ID images; no source marker truth exported."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from photometry import SIZE,SC,TRAIN,camera
from source_oracle import source,render
D=Path(__file__).parent
PALETTE=np.array([[225,63,64],[65,195,83],[65,122,229],[229,180,55],[163,158,156],[242,240,238]],np.uint8)
def grid(pic):
 out=Image.fromarray(pic.copy());dr=ImageDraw.Draw(out);font=ImageFont.truetype('DejaVuSans.ttf',13)
 for x in range(40,SIZE-10,40):
  dr.line((x,15,x,SIZE-1),fill=(194,190,193),width=1);dr.text((x-11,2),str(x),font=font,fill='black')
 for y in range(40,SIZE-10,40):
  dr.line((26,y,SIZE-1,y),fill=(194,190,193),width=1);dr.text((1,y-8),str(y),font=font,fill='black')
 return out
if __name__=='__main__':
 P,F,I,_,stats=source()
 for i,ang in enumerate(TRAIN[:4]):
  vi,rgb=render(P,F,I,camera(*ang))
  Image.fromarray(rgb).save(D/f'train/rgb-{i:02}.png')
  Image.fromarray(PALETTE[vi]).save(D/f'train/id-{i:02}.png')
  grid(rgb).save(D/f'annotation/rgb-grid-{i:02}.png');grid(PALETTE[vi]).save(D/f'annotation/id-grid-{i:02}.png')
 (D/'train/initial-cameras.json').write_text(json.dumps({'size':SIZE,'scale':SC,'angles':TRAIN[:4],'cameras':[camera(*a).tolist()for a in TRAIN[:4]],'paletteRGB':PALETTE.tolist(),'scope':'four actually acquired reference RGB and visible source component-ID oracle color passes; no marker coordinates/depth/truth'},indent=1))
 print('captured four actual source images')
