"""Exact fixed-camera ordinary gray pixel diagnostic of old cap dark stripe; no render or score tuning."""
from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image
D=Path(__file__).parent;L=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_LONG_WORK}'));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg=json.load(open(D/'neck-close-config.json'));assert cfg['W']==320 and cfg['H']==380 and cfg['cols']==5;assert all(v['mode']=='gray' or v['mode']=='clay' for v in cfg['views'][15:20])
# Actual head cap y=1.315649986, fixed target1.358, span.19/380 pixels. Projected row center 274.7.
y=cfg['H']/2-(1.315649986-cfg['views'][15]['target'][1])*cfg['H']/cfg['views'][15]['span'];assert 274<y<276
rows={}
for name,root in [('long',L),('adaptive',D)]:
 im=np.array(Image.open(root/'neck-close.png').convert('RGB'),float);assert im.shape==(1520,1600,3);r=[]
 for k in range(5):
  a=im[3*380:4*380,k*320:(k+1)*320];g=a[255:311,140:180].mean((1,2));ys=np.arange(255,311);r.append({'viewIndex':k,'yaw':cfg['views'][15+k]['yaw'],'xBounds':[140,180],'capProjected275BandMeanRGB255':float(g[(ys>=274)&(ys<=276)].mean()),'upperShaft262to266MeanRGB255':float(g[(ys>=262)&(ys<=266)].mean()),'lower282to286MeanRGB255':float(g[(ys>=282)&(ys<=286)].mean()),'lowestRow255to310':int(ys[np.argmin(g)]),'lowestMeanRGB255':float(g.min()),'allCentralStripRows255to310':g.tolist()})
 rows[name]={'actualOrdinaryCaptureSHA256':sha(root/'neck-close.png'),'pixelRows':r,'meanCapBandRGB255':float(np.mean([x['capProjected275BandMeanRGB255']for x in r]))}
rec={'actualProjectedInheritedCapRimY':y,'scope':'Post-held descriptive exact actual neutral gray RGB same-camera central strip, no shader adjustment, both genuine native exports. Raw means not shape/objective or artist judgment; residual lower physical roll still visible. No new render or fit.','rows':rows};(D/'visual-diagnosis.json').write_text(json.dumps(rec,indent=2)+'\n');print({k:v['meanCapBandRGB255']for k,v in rows.items()})
