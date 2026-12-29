"""Native original CC0 Akane direct rig diagnostic; source-compatible ZXY mapping, no Unity/PhysBone engine."""
from qualify import *
from PIL import Image
from io import BytesIO
from base.qa.render_views import Camera,raster
import time
NAMES=('dog_ear.L.001','dog_ear.R.001')
TRAIN=(0,90);HELD=(-65,-35,35,65,135);TRAIN_N=224;HELD_N=384
LO=np.tile([-35.,-120.,-35.],2);HI=-LO
ZERO=np.zeros(6);YIDX=np.array([1,4])
def load_model():
 raw,clips,meta=source();g,ear,names,B,pp,L,J,w,rW,_=rig(raw)
 neu,_=parse_rotation_clip(clips['CE_00.anim'],True)
 with zipfile.ZipFile(Z)as z:
  tx=[z.read(next(n for n in z.namelist()if n.endswith('/'+f)))for f in ('EX3_Body1.png','EX3_hair.png')]
 tex=[np.asarray(Image.open(BytesIO(a)).convert('RGB'))for a in tx]
 src=g['Body'];cs=components(src['P'],src['F']);ts=np.r_[0,np.cumsum([len(q)-2 for q in src['F']])]
 ids=(0,2,3,5,8,9,13,14,17,18,31,34,35,52)
 ti=np.concatenate([np.concatenate([np.arange(ts[k],ts[k+1])for k in cs[i]['rawFaceIndices']])for i in ids])
 P=[src['P']];F=[src['T'][ti]];UV=[src['TU'][ti]];ma=[src['TM'][ti]];off=len(src['P'])
 for k in ('Hair_ahoge','Hair_back','Hair_front','Hair_side'):
  q=g[k];P.append(q['P']);F.append(q['T']+off);UV.append(q['TU']);ma.append(np.ones(len(q['T']),int));off+=len(q['P'])
 P=np.vstack(P);F=np.vstack(F);UV=np.concatenate(UV);ma=np.concatenate(ma)
 return {'srcSHA':sha(raw),'ear':ear,'names':names,'B':B,'parents':pp,'L':L,'J':J,'W':w,'neu':neu,'hostP':P,'hostF':F,'hostUV':UV,'hostMAT':ma,'tex':tex,'textureSHA':[sha(a)for a in tx]},clips
def offsets(m,author):
 return np.concatenate([author[k]-m['neu'][k]for k in NAMES])
def pos(m,v):
 v=np.asarray(v,float).reshape(2,3)
 delta={k:unity_to_fbx(m['neu'][k]).T@unity_to_fbx(m['neu'][k]+v[i])for i,k in enumerate(NAMES)}
 return pose(m['ear'],m['names'],m['B'],m['parents'],m['L'],m['J'],m['W'],delta)[0]
def paint(im,hit,bc,uv,material,tex,valid=None):
 ok=hit>=0
 if valid is not None:ok&=valid
 for k,t in enumerate(tex):
  v=ok&(material[np.maximum(hit,0)]==k);u=np.einsum('ni,nij->nj',bc[v],uv[hit[v]])
  x=np.clip(np.floor(u[:,0]*t.shape[1]).astype(int),0,t.shape[1]-1);y=np.clip(np.floor((1-u[:,1])*t.shape[0]).astype(int),0,t.shape[0]-1);im[v]=t[y,x]
 return im
def cache(m,y,n):
 cam=Camera([0,1.34,.025],.36,y,0,(n,n));h,b,d=raster(cam(m['hostP']),m['hostF'],cam.size,one_sided=False)
 im=np.full((n,n,3),240,np.uint8);paint(im,h,b,m['hostUV'],m['hostMAT'],m['tex'])
 return cam,im,d
def render(m,p,c):
 cam,base,hd=c;h,b,d=raster(cam(p),m['ear']['T'],cam.size,one_sided=False);visible=(h>=0)&(d>hd)
 im=base.copy();paint(im,h,b,m['ear']['TU'],np.ones(len(m['ear']['T']),int),m['tex'],visible)
 return im,visible
def render_full(m,p,c):
 cam,_,_=c;P=np.vstack((m['hostP'],p));F=np.vstack((m['hostF'],m['ear']['T']+len(m['hostP'])));UV=np.concatenate((m['hostUV'],m['ear']['TU']));MAT=np.r_[m['hostMAT'],np.ones(len(m['ear']['T']),int)]
 h,b,d=raster(cam(P),F,cam.size,one_sided=False);im=np.full((*cam.size,3),240,np.uint8);paint(im,h,b,UV,MAT,m['tex'])
 return im,h>=len(m['hostF'])
def masks(im,neutral):
 return np.any(im!=240,axis=2),np.max(abs(im.astype(np.int16)-neutral.astype(np.int16)),axis=2)>4
def obs_loss(pred,targ,neutral):
 ps,pc=masks(pred,neutral);ts,tc=masks(targ,neutral);n=max(int(tc.sum()),1)
 rgb=float(abs(pred.astype(np.int16)-targ.astype(np.int16)).sum()/(765*n))
 outline=float((ps^ts).sum()/n)
 return rgb+.15*outline
def quality(pred,targ,neutral):
 ps,pc=masks(pred,neutral);ts,tc=masks(targ,neutral)
 return {'loss':obs_loss(pred,targ,neutral),'visibleForegroundIoU':float((ps&ts).sum()/max((ps|ts).sum(),1)),'changedCueIoU':float((pc&tc).sum()/max((pc|tc).sum(),1)),'targetChangedPixels':int(tc.sum()),'sourcePredChangedPixels':int(pc.sum())}
def write_json(path,v):Path(path).write_text(json.dumps(v,indent=2)+'\n')
if __name__=='__main__':
 m,clips=load_model();p=pos(m,ZERO);dev=offsets(m,parse_rotation_clip(clips['CE03_wink.anim']));q=pos(m,dev)
 rows=[]
 for y in TRAIN:
  c=cache(m,y,TRAIN_N)
  for v,k in ((p,'neutral'),(q,'actual-author-CE03-dev')):
   a,aa=render(m,v,c);b,bb=render_full(m,v,c)
   rows.append({'yaw':y,'source':k,'ordinaryPixelMismatch':int(np.any(a!=b,axis=2).sum()),'earOwnerMismatch':int((aa^bb).sum())})
 cache_c={y:cache(m,y,TRAIN_N)for y in TRAIN};t=time.monotonic()
 for i in range(8):
  for y in TRAIN:render(m,q,cache_c[y])
 receipt={'rendererParity':rows,'developmentActualRGBChange':[int(masks(render(m,q,cache_c[y])[0],render(m,p,cache_c[y])[0])[1].sum())for y in TRAIN],'eightTwoViewRenderSeconds':time.monotonic()-t,'sourceSHA':m['srcSHA'],'nativeTextureSHA':m['textureSHA']}
 write_json(D/'renderer-dev-parity.json',receipt);print(receipt)
