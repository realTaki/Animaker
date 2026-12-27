"""R21 → R22 actual part-ID raster located the excess right temple feather.
Local body width adjustment preserves coarse roots, fixed 3D surfaces and
same head; strict actual physical tests remain mandatory.
"""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();D=json.loads(a.source.read_text())
for r in D['ribbons']:
 n=r['name']
 if n not in {'right temple feather','left outward fringe sweep','left long lock','left inward curl','right long lock','right stray'}:continue
 v=np.array(r['rows']);C=v.mean(1);R=v-C[:,None];t=np.linspace(0,1,len(v))
 smooth=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
 if n=='right temple feather':
  g=np.exp(-((t-.58)/.24)**2);R*=1-.48*g[:,None,None];C[1:-1]=(C[:-2]+2*C[1:-1]+C[2:])/4;C[:,1]+=.025*smooth((t-.65)/.35)
 elif n=='left outward fringe sweep':
  g=np.exp(-((t-.60)/.29)**2);R*=1-.24*g[:,None,None];C[:,1]+=.05*smooth((t-.65)/.35)
 else:
  g=smooth((t-.45)/.55);R*=1-.22*g[:,None,None]
 r['rows']=np.round(C[:,None]+R,6).tolist()
D['source']+='; real part-ID raster isolated right temple feather silhouette and locally narrowed front locks'
a.out.write_text(json.dumps(D,separators=(',',':')))
