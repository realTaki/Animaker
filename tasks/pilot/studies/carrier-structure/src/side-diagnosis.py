import numpy as np,json
from PIL import Image
from scipy.ndimage import binary_fill_holes,label
root='study'
a=np.array(Image.open(root+'/baseline-actual.png').convert('RGB'));j=json.load(open(root+'/baseline-source-contour.json'));s=j['scale'];trans=j['translation'];H,W=520,480
cams=json.load(open(root+'/cameras.json'))
def source(i):
 im=Image.open(f'{root}/source-frame-{cams[i]["bare"]:03}.png').convert('RGB')
 a=np.asarray(im.transform((W,H),Image.Transform.AFFINE,(1/s,0,-trans[0]/s,0,1/s,-trans[1]/s),resample=Image.Resampling.BILINEAR,fillcolor=(192,194,196)))
 r,g,bb=a.astype(int).transpose(2,0,1);raw=(r-bb>14)&(r>115)&(g>75)&(bb>55);lab,n=label(raw);idx=np.bincount(lab.ravel());idx[0]=0;return a,binary_fill_holes(lab==idx.argmax())
for i in [2,4]:
 im,m=source(i); v=a[2600:3120,i*480:(i+1)*480]; f=(v[:,:,0]>128)&(v[:,:,2]<80)
 print(cams[i])
 for y in range(95,435,10):
  q=np.flatnonzero(f[y]);p=np.flatnonzero(m[y])
  if len(q)and len(p):print(y, int(round((y-trans[1])/s)), q[0],q[-1],p[0],p[-1],q[0]-p[0],q[-1]-p[-1],v[y,max(q[0]-2,0)].tolist(),v[y,min(q[-1]+2,479)].tolist())
