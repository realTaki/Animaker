"""Reconstruct the exact input packet from authorized original Willow inputs and existing measured source annotations."""
from pathlib import Path
import argparse,cv2,numpy as np,json,hashlib
from scipy.ndimage import label,sum as nsum
from PIL import Image
D=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);a=p.parse_args();R=a.repo
src=R/'tasks/willow/inputs';d=D/'source';d.mkdir(exist_ok=True)
v=src/'turntables/willow-gemini-turntable-silent.mp4';sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
for rel,expect in json.loads((d/'input-hashes.json').read_text()).items():
 assert sha(src/rel)==expect,rel
notes=json.loads((d/'archived-notes.json').read_text());notes['film']=str(v.resolve());(d/'notes.json').write_text(json.dumps(notes,indent=2)+'\n')
cap=cv2.VideoCapture(str(v))
for frame,name in [(0,'front'),(80,'side')]:
 cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,im=cap.read();assert ok
 q=im[10:600,380:900,::-1].copy();paper=np.median(np.concatenate([q[:12].reshape(-1,3),q[:,:6].reshape(-1,3)]),0)
 l,n=label(np.abs(q.astype(int)-paper).max(2)>16);m=l==1+int(np.argmax(nsum(np.ones_like(l,bool),l,range(1,n+1))));top=int(np.flatnonzero(m.sum(1)>3)[0]);assert top==41
 Image.fromarray(q[top:top+465]).save(d/(name+'.png'))
cap.release()
