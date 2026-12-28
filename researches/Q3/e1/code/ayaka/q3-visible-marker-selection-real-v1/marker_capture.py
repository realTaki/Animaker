"""Source-assisted ray oracle after visible manual annotation and initial images are frozen."""
from pathlib import Path
import json,time,hashlib,numpy as np
from PIL import Image
from photometry import SIZE,SC,TRAIN,camera
from source_oracle import source,render,oracle_visible
from initial_capture import PALETTE
D=Path(__file__).parent
def raypoint(P,F,I,cam,x,y,k,vis):
 if vis[y,x]!=k:return None
 pp=(np.array([x+.5,y+.5])-SIZE/2)*[1/SC,-1/SC]
 q=P@cam.T;t=q[F];u=t[:,1,:2]-t[:,0,:2];v=t[:,2,:2]-t[:,0,:2];d=pp-t[:,0,:2];det=u[:,0]*v[:,1]-u[:,1]*v[:,0];ok=np.abs(det)>1e-12;s=np.where(ok,det,1.)
 b=(d[:,0]*v[:,1]-d[:,1]*v[:,0])/s;c=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/s;a=1-b-c;ok&=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)
 if not ok.any():return None
 z=np.sum(np.c_[a,b,c]*t[:,:,2],axis=1);z[~ok]=-np.inf;j=int(np.argmax(z))
 if I[j]!=k:return None
 return np.r_[pp,z[j]]@cam
def initial(P,F,I):
 data=[]
 for i,ang in enumerate(TRAIN[:4]):
  vi,rgb=render(P,F,I,camera(*ang))
  assert np.array_equal(rgb,np.asarray(Image.open(D/f'train/rgb-{i:02}.png')))
  assert np.array_equal(PALETTE[vi],np.asarray(Image.open(D/f'train/id-{i:02}.png')))
  data.append((vi,rgb))
 return data
def selected(P,F,I,ann,ini):
 markers=[];status=[]
 for m in ann['markers']:
  i=m['view'];x,y=m['pixel'];k=m['component'];p=raypoint(P,F,I,camera(*TRAIN[i]),x,y,k,ini[i][0])
  if p is None:status.append({'marker':m['marker'],'status':'invalid-visible-ray'});continue
  if any(s['label']==k and np.linalg.norm(s['P']-p)<.001 for s in markers):
   status.append({'marker':m['marker'],'status':'duplicate-within-1mm'});continue
  q=dict(marker=m['marker'],label=k,bin=None,P=p)
  # The actual selected pixel must itself reproduce as the same visible oracle mark.
  assert oracle_visible(P,F,p,camera(*TRAIN[i]),ini[i][0],k)==[x,y]
  markers.append(q);status.append({'marker':m['marker'],'status':'valid'})
 return markers,status
def source_oracle_observe(P,F,I,marks,ang,vi):
 cam=camera(*ang);obs={}
 for m in marks:
  p=oracle_visible(P,F,m['P'],cam,vi,m['label'])
  if p is not None:obs[m['marker']]=p
 return obs
if __name__=='__main__':
 # Frozen manual image marks are the only selection input before further source views.
 assert not (D/'train/rgb-04.png').exists()
 ann=json.loads((D/'annotation/marks.json').read_text());P,F,I,A,stats=source();ini=initial(P,F,I);B,status=selected(P,F,I,ann,ini)
 (D/'train/manual-validity.json').write_text(json.dumps({'target':16,'status':status,'valid':len(B),'invalid':16-len(B),'scope':'true visible initial pixel ray and duplicate guard, no source XYZ'},indent=1))
 obsA=[];obsB=[]
 for i,ang in enumerate(TRAIN):
  if i<4:vi,rgb=ini[i]
  else:
   vi,rgb=render(P,F,I,camera(*ang));Image.fromarray(rgb).save(D/f'train/rgb-{i:02}.png');Image.fromarray(PALETTE[vi]).save(D/f'train/id-{i:02}.png')
  base={'view':i,'angle':list(ang),'camera':camera(*ang).tolist()}
  aa=source_oracle_observe(P,F,I,A,ang,vi);bb=source_oracle_observe(P,F,I,B,ang,vi)
  obsA.append({**base,'marks':aa});obsB.append({**base,'marks':bb});print(i,ang,len(aa),len(bb),flush=True)
 for name,obs,roster in [('A',obsA,[m['marker']for m in A]),('B',obsB,[m['marker']for m in ann['markers']])]:
  (D/f'train/{name}-observations.json').write_text(json.dumps({'markers':roster,'size':SIZE,'scale':SC,'views':obs,'scope':'source-assisted actual currently visible persistent markers, camera data and integer pixels only'},indent=1))
 print('B valid',len(B),'/16')
