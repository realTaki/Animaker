from pathlib import Path
import cv2,numpy as np,json,hashlib,sys,time,platform
from PIL import Image,ImageDraw,ImageFont
R=Path(sys.argv[1]); D=Path(sys.argv[2]); inp=R/'tasks/manju/inputs'
rec={}
for p in inp.rglob('*'):
 if p.is_file():rec[str(p.relative_to(inp))]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
for file in ['gemini-bald-bust.mp4','gemini-full-body-with-hair.mp4']:
 path=inp/'turntables'/file; cap=cv2.VideoCapture(str(path))
 n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS)
 sz=(int(cap.get(3)),int(cap.get(4)))
 frames=list(map(int,np.linspace(0,n-1,12))); thumb=(180,320); canvas=Image.new('RGB',(6*180,2*350),'white'); dr=ImageDraw.Draw(canvas)
 for k,f in enumerate(frames):
  cap.set(1,f); ok,im=cap.read()
  if ok:
   p=Image.fromarray(im[:,:,::-1]); p.thumbnail(thumb)
   canvas.paste(p,((k%6)*180,(k//6)*350))
   dr.text(((k%6)*180+4,(k//6)*350+320),f'{file.split("-")[1]} f{f}',fill='black')
 cap.release(); canvas.save(D/(file+'.jpg'),quality=90)
 rec['turntables/'+file].update(frames=n,fps=fps,dimensions=sz)
for file in ['design/generated-front-concept.png','views/body/generated-four-view.png','views/head-with-hair/generated-eight-view.png','views/head-bald/front-from-turntable.png']:
 p=Image.open(inp/file); p.thumbnail((1200,1000));p.convert('RGB').save(D/(Path(file).stem+'.jpg'),quality=94)
(D/'input-receipt.json').write_text(json.dumps(rec,indent=2))
