"""Original actual Sick closed-component qualification probe; no candidate, no fit."""
import os
import sys,collections,ast
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
sys.path[:0]=[str(Path(os.environ['ANIMAKE_FBX_HELPERS']).resolve(strict=True)),str(Path(os.environ['ANIMAKE_REPO']).resolve(strict=True)/'base/qa')]
from donor_probe import raw_zip,mesh_data
from render_views import Camera,raster,clay
from strict_crossing_gate import exact
g=mesh_data(raw_zip('Sick_v1.1.zip','Sick.fbx'));z=g['Hair_Back'];P,T=z['P'],z['T']
s=ast.parse((Path(os.environ['ANIMAKE_REPO']).resolve(strict=True)/'researches/Q3/e13/audit.py').read_text());need={'union','dense','vertex_groups'}
exec(compile(ast.Module(body=[q for q in s.body if isinstance(q,ast.FunctionDef)and q.name in need],type_ignores=[]),'h','exec'))
W=dense(union(len(P),cKDTree(P).query_pairs(1e-7,output_type='ndarray')));L=vertex_groups(W[T],int(W.max()+1))
S=270;im=Image.new('RGB',(S*3,(S+20)*2+30),'#eeeae2');d=ImageDraw.Draw(im);F=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',13);d.text((5,5),'Sick native closed components 7 / 28 / 41, qualification only',font=F,fill='black')
for j,i in enumerate([7,28,41]):
 t=T[L==i-1];u=np.unique(t);p=P[u];t=np.searchsorted(u,t);ctr=(p.max(0)+p.min(0))/2;span=np.ptp(p,axis=0).max()*1.2;ms=[]
 print(i,len(t),len(p),'strictself',len(exact(p.astype(float),t,np.ones(len(t),bool))))
 for k,y in enumerate([0,90]):
  c=Camera(ctr,span,y,0,(512,512));h,b,z=raster(c(p),t,c.size,one_sided=False);a=h>=0;ms.append(a);x=clay(p,t,h,c);yy=30+k*(S+20);im.paste(Image.fromarray(x).resize((S,S)),(j*S,yy));d.text((j*S+4,yy+S+2),f'{i} yaw{y}, {len(t)}T',font=F,fill='black')
 a,b=ms;rr=np.flatnonzero(a.any(1)&b.any(1));single=lambda m: [np.sum(np.diff(np.flatnonzero(m[y]))>1)==0 for y in rr]
 print('rows',len(rr),'single joint',np.mean(np.array(single(a))&np.array(single(b))))
im.save('/tmp/sick-closed-hair-qualification62.jpg',quality=92)
