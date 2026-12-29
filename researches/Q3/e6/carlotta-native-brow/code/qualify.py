from pathlib import Path
import os
import sys,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster,clay
from strict_crossing_gate import exact,cross_exact
d=np.load('private-native.npz');C=np.array([.00055,1.584,-.045]);SPAN=.25;S=620
# source real opaque head-near external context + real all fringe members. Eye materials overlap but not eyebrow ROI.
base={f'm{k}':(d[f'p{k}'],d[f'f{k}'])for k in [0,1,7,8,20,22,23,24,25,26,27,29,30]}
hair={f'h{i}':(d[f'p19_{i}'],d[f'f19_{i}'])for i in range(1,9)};brows={f'b{i}':(d[f'p28_{i}'],d[f'f28_{i}'])for i in (1,2)}
def draw(cam,models):
 parts=list(models); P=[];F=[];o=[];off=0
 for i,k in enumerate(parts):
  p,f=models[k];P.append(p);F.append(f+off);o.extend([i]*len(f));off+=len(p)
 P=np.vstack(P);F=np.vstack(F);o=np.array(o);hit,_,near=raster(cam(P),F,cam.size,False);own=np.full(hit.shape,-1,'i2');own[hit>=0]=o[hit[hit>=0]]
 return {k:own==i for i,k in enumerate(parts)},near,clay(P,F,hit,cam)
a=[];font=lambda s:ImageFont.load_default(size=s)
fig=Image.new('RGB',(3*390,3*390+85),(245,242,236));g=ImageDraw.Draw(fig);g.text((10,8),'Private noncommercial actual Carlotta | native opaque brow / hair source qualification',font=font(20),fill='#243442');g.text((10,37),'Source native rest. No fit. Each row different observed yaw. Left clay · brow visible (cyan) · isolated changing hair owners',font=font(14),fill='#243442')
for j,yaw in enumerate((180,135,90)):
 c=Camera(C,SPAN,yaw,0,size=(S,S));z,nd,im=draw(c,{**base,**hair,**brows});h0,_,_=draw(c,{**base,**brows});obs={};bs={}
 for k in brows:
  nohair=int(h0[k].sum());full=int(z[k].sum());bs[k]={'nohair_visible':nohair,'full_visible':full,'fraction':full/nohair if nohair else None,'blocking_by_target':{}}
 for k in hair:
  h1,_,_=draw(c,{**base,**{a:v for a,v in hair.items()if a!=k},**brows})
  for b in brows:bs[b]['blocking_by_target'][k]=int((h1[b]&~z[b]).sum())
  iso,_,_=draw(c,{k:hair[k]});obs[k]={'isolated_pixels':int(iso[k].sum()),'visible_pixels':int(z[k].sum())}
 a.append({'yaw':yaw,'brows':bs,'hair':obs})
 color=np.array(im);color[z['b1']|z['b2']]=[32,196,205];hidden=(h0['b1']|h0['b2'])&~(z['b1']|z['b2']);color[hidden]=(color[hidden]*.2+np.array([220,84,76])*.8).astype('u1')
 owner=np.array(im);pal={3:(82,183,92),4:(76,153,224),5:(206,113,188)}
 for i,rgb in pal.items():owner[z[f'h{i}']]=rgb
 for k,x in enumerate([im,color,owner]):fig.paste(Image.fromarray(x).resize((370,370)),(k*390,j*390+79))
 g.text((10,j*390+62),f'Yaw {yaw}',font=font(13),fill='#243442')
fig.save('private-source-qualification.jpg',quality=91)
targets={}
for i in (3,4,5):
 p,f=hair[f'h{i}'];ed=np.stack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]),axis=1).reshape(-1,2);ed.sort(1);E,N=np.unique(ed,axis=0,return_counts=True);vol=np.sum(np.einsum('ij,ij->i',p[f[:,0]],np.cross(p[f[:,1]],p[f[:,2]])))/6
 targets[i]={'T':len(f),'self':len(exact(p,f,np.ones(len(f),bool))),'boundary':int((N==1).sum()),'nonmanifold':int((N>2).sum()),'Euler':len(p)-len(E)+len(f),'signed_volume_mm3':vol*1e9,'source_context_pairs':{k:len(cross_exact(p,f,q,g))for k,(q,g)in {**base,**{k:v for k,v in hair.items()if k!=f'h{i}'},**brows}.items()}}
Path('private-training-qual.json').write_text(json.dumps({'camera':{'center_m':C.tolist(),'span_m':SPAN,'S':S},'training':a,'targets':targets},indent=2))
for v in a:print(v['yaw'],v['brows'])
for k,v in targets.items():print(k,v)
