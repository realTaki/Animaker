"""Image-only eligibility; prediction functions separate, no source UV/geometry imports."""
import numpy as np
from scipy.ndimage import gaussian_filter,sobel,distance_transform_edt
OWNERS=(2,13,14)
def linear(x):
 x=np.asarray(x,float);return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def parts(rgb,owner):
 lum=linear(rgb/255.)@np.array([.2126,.7152,.0722]);g=gaussian_filter(lum,.7);gx=sobel(g,1)/8;gy=sobel(g,0)/8
 xx=gaussian_filter(gx*gx,2);yy=gaussian_filter(gy*gy,2);xy=gaussian_filter(gx*gy,2);energy=xx+yy;coh=np.sqrt((xx-yy)**2+4*xy*xy)/np.maximum(energy,1e-12)
 fields=[]
 for o in OWNERS:
  mask=owner==o;d=distance_transform_edt(np.pad(mask,1))[1:-1,1:-1];safe=d>=10;s=gaussian_filter(d,1.5);ax=sobel(s,1)/8;ay=sobel(s,0)/8;mag=np.hypot(ax,ay);va=safe&(mag>=.15);vb=safe&(energy>=.00005)&(coh>=.5)
  fields.append((o,safe,d,ax,ay,va,vb))
 return lum,xx,yy,xy,energy,coh,fields
