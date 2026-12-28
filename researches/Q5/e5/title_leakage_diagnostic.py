"""Posthoc inspection of nominal extraction contamination; no alternate crop or acceptance metric."""
from pathlib import Path
import json,hashlib,argparse
import numpy as np
from PIL import Image
from scipy.ndimage import label
from masks import cells
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--out',type=Path);a=p.parse_args();R=a.root;P=json.loads((R/'acquisition-seal.json').read_text());out=[]
for q in P['rows']:
 if q['arm']not in ['A','B3']:continue
 rgb=np.asarray(Image.open(R/q['raw']).convert('RGB'));M={v['name']:m for v,m in cells(rgb)};rows={}
 for k in ['SCLERA','IRIS','PUPIL','HIGHLIGHTS']:
  m=M[k];z,n=label(m);components=[]
  for i in range(1,n+1):
   yy,xx=np.where(z==i);components.append({'pixels':int(len(xx)),'bbox_xyxy_256':[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]})
  rows[k]={'total_nominal_foreground_pixels':int(m.sum()),'foreground_pixels_top10pct_of_payload':int(m[:26].sum()),'components':components}
 out.append({'role':q['role'],'arm':q['arm'],'sha256':q['raw_sha256'],'nominal_components':rows})
v={'scope':'Posthoc actual mask-component location audit prompted by black label remnants visible above the eye in the exact overlay. No title removal, threshold change, alternate containment metric or gate. Actual green-screen extraction can include nominal label leakage; use fixed direct-use proxy only, not inferred physical pupil overlap.','mask_diagnostics_sha256':hashlib.sha256((R/'mask-diagnostics.json').read_bytes()).hexdigest(),'rows':out};(a.out or R/'title-leakage-diagnostic.json').write_text(json.dumps(v,indent=2)+'\n')
for q in out:
 t=q['nominal_components']['PUPIL'];print(q['role'],q['arm'],'Pupil nominal fg',t['total_nominal_foreground_pixels'],'top26rows',t['foreground_pixels_top10pct_of_payload'],'components',[x['pixels']for x in t['components']])
