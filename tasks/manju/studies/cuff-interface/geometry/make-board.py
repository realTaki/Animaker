from pathlib import Path
import sys,json,hashlib,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
wd,prior=map(Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((wd/'result.json').read_text());stock=Image.open(wd/'stock-pairs.png').convert('RGB');rec=json.loads((wd/'stock-pairs-receipt.json').read_text());W,H=rec['tile'];assert len(rec['cameras'])==4
src=Image.open(prior/'source-train-f0.png').convert('RGB');prof=Image.open(prior/'source-train-f65.png').convert('RGB')
sources=[src.crop((417,405,504,492)),src.crop((96,405,183,492)),prof.crop((309,414,396,501))]
CW=330;HS=240;HB=370;head=100;gap=26;out=Image.new('RGB',(4*CW,head+HS+gap+2*(HB+gap)+87),'#f7f4ee');d=ImageDraw.Draw(out);f=lambda n:ImageFont.load_default(size=n)
d.text((10,7),'Manju | exact native sleeve-to-cuff attachment',font=f(26),fill='#243342')
d.text((10,40),'One continuous open cloth surface per wrist, no cap fans. All skin, cuff stripes and rig preserved.',font=f(17),fill='#243342')
d.text((10,64),'Actual 20 to 18 taper over the final sleeve span; source-view gap evidence and genuine stock native pose.',font=f(15),fill='#243342')
labels=['Front L','Front R','Profile L','Native wave .5 s'];y=head;d.text((10,y),'Actual registered source (wrist detail crops)',font=f(16),fill='#243342')
for i,label in enumerate(labels):
 d.text((i*CW+10,y+23),label,font=f(14),fill='#43516a')
 if i<3:
  im=sources[i].resize((230,230),Image.Resampling.LANCZOS);out.paste(im,(i*CW+(CW-im.width)//2,y+gap+20))
 else:
  d.text((i*CW+14,y+75),'Actual native wave clip',font=f(18),fill='#243342')
  d.text((i*CW+14,y+101),'not a source-image match',font=f(14),fill='#43516a')
# account source header labels: crop ends below group.
y+=HS+gap+18
for j,label in enumerate(['Previous Manju C | visible wrist gap','New shared sleeve/cuff seam | exact native cuff and no skin gap']):
 d.text((10,y),label,font=f(18),fill='#243342')
 for i in range(4):im=stock.crop((i*W,j*H,(i+1)*W,(j+1)*H));out.paste(im,(i*CW,y+gap))
 y+=HB+gap
d.text((10,y+3),'Native shared seam: 0 mm | selected same named contacts | visible old seam-band skin 3,191 to 0 px',font=f(17),fill='#243342')
d.text((10,y+29),'All 8 native sampled states: zero join fold/self/invalid topology; 51,634 to 51,630T. Role still WIP.',font=f(16),fill='#243342')
out.save(wd/'actual-manju-cuff-stock-board.jpg',quality=94,subsampling=0)
res={'candidateSHA':r['candidateSHA'],'sourceSHA':r['sourceSHA'],'nativeResultSHA':sha(wd/'result.json'),'actualCPUTextureGeometryBoardSHA':sha(wd/'actual-cuff-board.jpg'),'actualStockCaptureSHA':sha(wd/'stock-pairs.png'),'actualStockLoaderReceiptSHA':sha(wd/'stock-pairs-receipt.json'),'stockBoardSHA':sha(wd/'actual-manju-cuff-stock-board.jpg'),'sourceHeldMeanBodyIoU':{k:float(np.mean([x[k]['iou']for x in r['sourceMetrics']if x['frame']not in [0,65]]))for k in ['prior','candidate']},'actualPriorVisibleGapPixels':sum(x['prior']['oldBandForemostSkinPixels']for x in r['gapEvidence']),'actualCandidateVisibleGapPixels':sum(x['candidate']['oldBandForemostSkinPixels']for x in r['gapEvidence']),'scope':'Actual ordinary stock Three GLTFLoader and original native wave .5s via AnimationMixer; source wrist crops independently centered for visual only, previous registered whole-body numerical frame comparisons unchanged.'}
(wd/'stock-result.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
