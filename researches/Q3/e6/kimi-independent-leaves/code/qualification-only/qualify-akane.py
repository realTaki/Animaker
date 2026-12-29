from pathlib import Path
import os
import sys,json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image,ImageDraw,ImageFont
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster,clay
z=np.load('private-akane-native.npz');C=[0,1.549,-.037];SPAN=.39;S=620
def group(v,f):
 E=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);n,l=connected_components(coo_matrix((np.ones(len(E)),tuple(E.T)),shape=(len(v),len(v))).tocsr(),directed=False);sz=np.bincount(l[f[:,0]]);o=sorted(range(n),key=lambda i:(-sz[i],float(v[l==i,0].mean())));ll=np.zeros(n,int);ll[o]=np.arange(1,n+1);l=ll[l];out={}
 for i in range(1,n+1):
  g=f[l[f[:,0]]==i];u,j=np.unique(g,return_inverse=True);out[i]=(v[u],j.reshape(-1,3))
 return out
head=group(z['p0'],z['f0']);hair=group(z['p1'],z['f1']);brows={'b1':head.pop(32),'b2':head.pop(33)};base={f'f{i}':x for i,x in head.items()};base.update({f'm{i}':(z[f'p{i}'],z[f'f{i}'])for i in range(2,5)});hair={f'h{i}':x for i,x in hair.items()}
def render(c,models):
 pp=[];ff=[];ran={};start=0;off=0
 for k,(p,f)in models.items():pp.append(p);ff.append(f+off);ran[k]=(start,start+len(f));off+=len(p);start+=len(f)
 p=np.vstack(pp);f=np.vstack(ff);h,_,n=raster(c(p),f,c.size,False);mask={k:(h>=a)&(h<b)for k,(a,b)in ran.items()}
 return mask,clay(p,f,h,c)
board=Image.new('RGB',(3*380,3*365+70),(246,243,238));g=ImageDraw.Draw(board);font=lambda n:ImageFont.load_default(size=n);g.text((8,8),'Actual CC0 Akane | native brow and hair | source qualification only',font=font(23),fill='#213849')
rows=[]
for j,yaw in enumerate((180,135,90)):
 c=Camera(C,SPAN,yaw,0,size=(S,S));b,im0=render(c,{**base,**brows});x,im=render(c,{**base,**brows,**hair});own=np.zeros((S,S),'u1')
 for i,k in enumerate(hair,1):own[x[k]]=i
 a={}
 for k in brows:
  bare=b[k];src=x[k];block=bare&~src;ob={}
  for name,v in hair.items():
   # actual visible nearest physical hair owner over a potentially visible brow.
   n=int((x[name]&block).sum())
   if n:ob[name]=n
  a[k]={'no_hair':int(bare.sum()),'full':int(src.sum()),'ratio':float(src.sum()/bare.sum())if bare.any()else None,'frontmost_hair_blocker_pixels':ob}
 rows.append({'yaw':yaw,'brows':a})
 z0=im0.copy();z0[b['b1']|b['b2']]=[34,191,204];z1=im.copy();z1[x['b1']|x['b2']]=[34,191,204];hidden=(b['b1']|b['b2'])&~(x['b1']|x['b2']);z1[hidden]=(z1[hidden]*.25+np.array([220,80,75])*.75).astype('u1')
 pal=np.random.default_rng(14).integers(60,227,size=(len(hair)+1,3),dtype='u1');z2=im.copy();selected=own>0;z2[selected]=(z2[selected]*.2+pal[own[selected]]*.8).astype('u1')
 # label actual owner locations
 for k,img in enumerate([z0,z1,z2]):
  tile=Image.fromarray(img).resize((345,345));d=ImageDraw.Draw(tile)
  if k==2:
   for i in range(1,len(hair)+1):
    yy,xx=np.where(own==i)
    if len(yy)<400:continue
    at=np.argmin((xx-np.median(xx))**2+(yy-np.median(yy))**2);d.text((int(xx[at]*345/S),int(yy[at]*345/S)),str(i),font=font(13),fill='white',stroke_width=2,stroke_fill='black')
  board.paste(tile,(k*380+10,j*365+65))
 g.text((8,j*365+45),f'{yaw}° · no hair / actual hair+brow / actual hair owner',font=font(13),fill='#213849')
board.save('private-akane-brow-qual.jpg',quality=92)
Path('akane-brow-qualification.json').write_text(json.dumps(rows,indent=2))
print(rows)
