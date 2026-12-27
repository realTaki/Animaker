"""Weak local ink/contour diagnostic of selected reliable side ear views.
Hand-marked fixed 460-crop ROIs include source and model pinna, avoid
eyes and most head silhouette. Detect contrasting pixels only, not a
claimed semantic segmentation or full ear anatomy score."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.ndimage import gaussian_filter,label
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('renders',type=Path);p.add_argument('out',type=Path);p.add_argument('--before',required=True);p.add_argument('--after',required=True);a=p.parse_args()
regions={86:(217,174,276,243),94:(204,174,249,248),174:(228,185,264,251),182:(193,184,244,249)}
def m(path,box):
 A=np.asarray(Image.open(path).convert('RGB')).astype(float);v=.299*A[:,:,0]+.587*A[:,:,1]+.114*A[:,:,2]
 contrast=gaussian_filter(v,2.3)-v
 mask=(v<172)&(contrast>15)&(v>22)
 l,t,r,b=box;yy,xx=np.where(mask[t:b,l:r]);return {'pixels':len(xx),'ink_box_xyxy':[int(xx.min()+l),int(yy.min()+t),int(xx.max()+l),int(yy.max()+t)] if len(xx) else None,'average_dark_strength':float(np.mean(contrast[yy+t,xx+l])) if len(xx) else None}
R=[]
for n,box in regions.items():
 z={'frame':n,'region':box,'source':m(a.source/f'raw-{n}.png',box),'before':m(a.renders/f'{a.before}-{n}.png',box),'after':m(a.renders/f'{a.after}-{n}.png',box)}
 R.append(z)
a.out.write_text(json.dumps({'scope':'Manual fixed side-camera ear ROI, camera unchanged, contrasting pixels; related shape and actual render must be inspected. This is not an anatomical landmark fit.', 'frames':R},indent=2));print(json.dumps(R,indent=2))
