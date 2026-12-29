"""Source-neutral only actual original CC0 Akane PC1.1 upper body. No original target key Vertices."""
import sys,numpy as np,json
from PIL import Image,ImageDraw
sys.path.insert(0,'private-replay/hand-planar-fit')
from native_body import *
g=load(raw(),False);assert not g['truth'];P=g['P'];F=g['T'];W=g['nativeWeights']
print('source original shoulder keys actual metadata only',{k:v for k,v in g['meta'].items()if 'Shoulder'in k})
print('source original native joints',[(k,int((v>.25).sum()))for k,v in W.items()if any(x in k.lower()for x in ('shoulder','upperarm','chest','neck'))])
for k,w in W.items():
 if k in ('Shoulder_L','UpperArm_L','Chest','Neck'):
  q=P[w>.25]
  print(k,'bounds',len(q),q.min(0)if len(q)else None,q.max(0)if len(q)else None)
CENTER=(.105,1.06,.0);SPAN=.31;N=768
out=[]
for y,p in [(0,0),(0,90),(90,0),(35,25),(-35,25),(180,0)]:
 C=Camera(CENTER,SPAN,y,p,(N,N));h,_,d=raster(C(P),F,C.size,one_sided=False);im=clay(P,F,h,C);fn=f'actual-neutral-{y}-{p}.png';Image.fromarray(im).save(fn);out.append((im,y,p))
 if y==0 and p==0:
  m=h>=0
  for x in [.05,.065,.08,.095,.11,.125,.14,.155,.17,.19,.21]:
   i=int(round(N/2+(x-CENTER[0])*N/SPAN-.5));q=np.flatnonzero(m[:,i]);print('front neutral actual column',x,'foreground top/bottom y',int(q[0])if len(q)else None,int(q[-1])if len(q)else None,'topYM',CENTER[1]-(q[0]+.5-N/2)*SPAN/N if len(q)else None,'runs',len(np.split(q,np.flatnonzero(np.diff(q)>1)+1))if len(q)else 0)
b=Image.new('RGB',(1200,840),'white');d=ImageDraw.Draw(b)
for i,(im,y,p)in enumerate(out):
 x=(i%3)*400;z=(i//3)*420;b.paste(Image.fromarray(im).resize((400,400)),(x,z+20));d.text((x+8,z+5),str((y,p)),fill='black')
b.save('actual-neutral-shoulder-scout.jpg',quality=92)
r={'sourceFBXSHA':sha(raw()),'sourceNativeVT':[len(P),len(F)],'originalSourceShapeMetadataOnly':{k:v for k,v in g['meta'].items()if k=='Shoulder_Slim'},'actualBoardSHA':hf('actual-neutral-shoulder-scout.jpg'),'scope':'Known original neutral source only; no source target dP, no candidate.'}
wr('scout.json',r);print('source scout',hf('scout.json'))
