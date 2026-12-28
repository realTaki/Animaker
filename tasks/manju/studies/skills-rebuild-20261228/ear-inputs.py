import cv2,sys,json
import numpy as np
from pathlib import Path
from PIL import Image
from scipy import ndimage as ndi
R=Path(sys.argv[1]);D=Path(sys.argv[2]);marks=json.load(open(R/'researches/Q2/e14/examples.json'))['Manju']['first tracing'];cap=cv2.VideoCapture(str(R/'tasks/manju/inputs/turntables/gemini-bald-bust.mp4'))
for name,frame in [('front',0),('side',88)]:
 cap.set(1,frame);ok,im=cap.read();assert ok
 rgb=im[40:760,60:680,::-1];a=rgb.astype(int);paper=np.median(np.concatenate([a[:12].reshape(-1,3),a[:,:6].reshape(-1,3)]),0);m=np.abs(a-paper).max(2)>10;l,n=ndi.label(m);m=l==1+int(np.argmax(ndi.sum(m,l,range(1,n+1))));top=np.flatnonzero(m.sum(1)>3)[0];crop=rgb[top:top+520];Image.fromarray(crop).save(D/(name+'.png'))
 print(name,frame,crop.shape,top+40)
(D/'ear-marks.json').write_text(json.dumps(marks,indent=2))
