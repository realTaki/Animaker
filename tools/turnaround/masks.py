"""Read visible eye anatomy from a real scene semantic pass, not the lit RGB.
Depth-test, rig, view change, groom occlusion and inverted hull are unchanged.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from measure import comp,xyextent
def eyes(im,sign=1):
 rgb=np.asarray(im).astype(int)[:,:,:3];r,g,b=rgb.transpose(2,0,1)
 aperture=(r<50)&(np.maximum(g,b)>195)&(np.minimum(g,b)<65);iris=(r<45)&(g<50)&(b>205)
 pieces=comp(aperture,7)[:2];pieces.sort(key=lambda m:np.where(m)[1].mean()*sign,reverse=True)
 result={}
 for which,mask in zip(['near','far'],pieces):
  x0,y0,x1,y1=xyextent(mask);yy,xx=np.where(mask);data={'area':int(mask.sum()),'bounds':list(map(int,[x0,y0,x1,y1]))}
  pts={}
  for k,use,ext,ix in [('L',xx<=x0+1,x0,0),('R',xx>=x1-1,x1,0),('Top',yy<=y0+1,y0,1),('Low',yy>=y1-1,y1,1)]:
   pts[which+'Aperture'+k]=[float(ext),float(np.median(yy[use]))] if ix==0 else [float(np.median(xx[use])),float(ext)]
  yy,xx=np.where(iris&mask)
  if len(xx):pts[which+'Iris']=[float((xx.min()+xx.max())*.5),float((yy.min()+yy.max())*.5)]
  data['landmarks']=pts;result[which]=data
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('ids',type=Path);p.add_argument('measurements',type=Path);p.add_argument('out',type=Path);a=p.parse_args();obs=json.loads(a.measurements.read_text());report={}
 for f in sorted(a.ids.glob('*.png')):
  angle=f.stem
  if not angle.lstrip('-').isdigit():continue
  e=eyes(Image.open(f),1 if int(angle)>=0 else -1);report[angle]=e
  if angle in obs:
   obs[angle]={k:v for k,v in obs[angle].items() if not (k.startswith(('near','far')) and ('Aperture' in k or 'Iris' in k))}
   for item in e.values():obs[angle].update(item['landmarks'])
 a.out.write_text(json.dumps(obs,indent=1)+'\n');(a.ids/'visible-eyes.json').write_text(json.dumps(report,indent=1)+'\n')
