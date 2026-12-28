import numpy as np, json, importlib.util
from PIL import Image
from scipy.ndimage import binary_fill_holes,label
from pathlib import Path
s0=json.load(open('study/baseline-source-contour.json'));s=s0['scale'];dx,dy=s0['translation'];cams=json.load(open('study/cameras.json'));source=[]
for i in (2,4):
 yaw=cams[i]['yaw'];f=cams[i]['bare'];im=Image.open(f'study/source-frame-{f:03}.png').convert('RGB');dxx=dx-12*np.sin(np.deg2rad(yaw))
 a=np.asarray(im.transform((480,520),Image.Transform.AFFINE,(1/s,0,-dxx/s,0,1/s,-dy/s),resample=Image.Resampling.BILINEAR,fillcolor=(192,194,196)))
 r,g,b=a.astype(int).transpose(2,0,1);raw=(r-b>14)&(r>115)&(g>75)&(b>55);la,n=label(raw);ct=np.bincount(la.ravel());ct[0]=0;m=binary_fill_holes(la==ct.argmax())
 profile=[]
 for row in range(70,432):
  p=np.flatnonzero(m[row])
  if len(p)<15:continue
  px=(p[-1] if i==2 else p[0])+.5
  # screen x=-sin(yaw)*Z_world +(240+sin(yaw)*cameraTargetZ*scale).
  Z=-np.sin(np.deg2rad(yaw))*(px-240)/(520/.34)-.006
  Y=1.554+(260-(row+.5))/(520/.34)
  local=(Y+.173519991)/1.11999997,(Z-.000720002104)/1.11999997
  profile.append([row,local[0]*1000,local[1]*1000])
 source.append(np.array(profile))
row=np.intersect1d(source[0][:,0],source[1][:,0]);s0=source[0][np.isin(source[0][:,0],row)];s1=source[1][np.isin(source[1][:,0],row)]
q=np.c_[s0[:,0],s0[:,1],(s0[:,2]+s1[:,2])/2,abs(s0[:,2]-s1[:,2])]
np.save('study/carrier-source-sagittal.npy',q)
p=np.asarray(json.load(open('study/rest-cage.json'))['low'])*1000
raw=np.asarray(json.load(open('tasks/pilot/profile/pilot-neutral-quads.json'))['vertices'])*1000
for y in range(1450,1641,10):
 t=q[np.argmin(abs(q[:,1]-y))]
 m=(abs(p[:,1]-y)<6)&(abs(p[:,0])<9)&(p[:,2]>10)
 print(y,'source',round(t[2],2),'LRdiff',round(t[3],2),'actual center',p[m,2].round(1).tolist(),'raw z',raw[m,2].round(1).tolist())
