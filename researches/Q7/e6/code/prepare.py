from pathlib import Path
import os
import sys,json,hashlib
import numpy as np
from PIL import Image
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_EAR_C_WORK']).resolve(strict=True)
sys.path.insert(0,str(R))
from acquire import original,camera,raster,sha,label
W=Path(__file__).parent
Cfile=R/'explicit-ridge/candidate-ridge-C.npz';assert sha(Cfile.read_bytes())=='844dfd9dcb035e029c0a00662664501e53b8a5b9b0d15f7c054641255ce47019'
g,e,s=original();P,T=g['P'],g['T'];hi=np.unique(T[~e]);H,HT=P[hi],np.searchsorted(hi,T[~e]);z=np.load(R/'inputs/host.npz');assert np.array_equal(H,z['P'])and np.array_equal(HT,z['T'])
np.savez(W/'host.npz',P=H,I=HT);np.savez(W/'base-natural-C.npz',P=np.load(Cfile)['P'],I=np.load(Cfile)['I'])
rows=[]
for y in [0,45,90]:
 for S in [180,360]:
  c=camera(y,0,S);h,_,_=raster(c(P),T,c.size,one_sided=False);m=h>=0;ear=m&e[np.maximum(h,0)];files={}
  for k,v in [('full',m),('ear',ear)]:
   p=W/'train'/f'y{y:03d}-{S}-{k}.png';Image.fromarray(v.astype('uint8')*255).save(p);files[k]=sha(p.read_bytes())
  rows.append({'camera':c.describe(),'visibleEarPx':int(ear.sum()),'filesSha':files})
(W/'train/receipt.json').write_text(json.dumps({'sourceSHA':'6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926','actualPriorNaturalCsha':sha(Cfile.read_bytes()),'hostSHA':sha((W/'host.npz').read_bytes()),'sourceTrainingRenderedPixelMasks':rows,'scope':'actual original source visible head+ear-ID segmentation in pinned cameras. No native source coordinates/depth/true held imagery to fitter'},indent=2)+'\n')
