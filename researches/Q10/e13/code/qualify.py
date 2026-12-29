"""Source-only neutral + actual original author development Option_Cheek1, no evaluation target or fit."""
from pathlib import Path
import sys,zipfile,tarfile,re,io,json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import os
R=Path(os.environ['ANIMAKE_Q10E13_REPO']);sys.path[:0]=[os.environ['ANIMAKE_Q10E13_DEPS'],str(R)]
from donor_probe import mesh_data,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;Z=Path(os.environ['ANIMAKE_Q10E13_SRC'])/'private/Sick_v1.1.zip'
sha=lambda x:hashlib.sha256(x).hexdigest()
paths={};assets={}
with zipfile.ZipFile(Z)as z:
 raw=z.read(next(n for n in z.namelist()if n.endswith('/Sick.fbx')));tx=z.read(next(n for n in z.namelist()if n.endswith('/Face_Color.png')))
 with z.open(next(n for n in z.namelist()if n.endswith('.unitypackage')))as zz,tarfile.open(fileobj=zz,mode='r|gz')as tar:
  for a in tar:
   if not a.isfile():continue
   k,_,ext=a.name.partition('/')
   if ext=='pathname'and a.size<4096:paths[k]=tar.extractfile(a).read().decode(errors='replace')
   if ext=='asset'and 0<a.size<120000:
    b=tar.extractfile(a).read()
    if b.startswith(b'%YAML')and b'Material:'in b:assets[k]=b
assert sha(raw)=='320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074'
mat={}
for k,n in paths.items():
 if n.endswith(('Face.mat','Translucent.mat')):
  a=assets[k];s=a.decode();f={t:re.search(r'^    - '+re.escape(t)+r':\s*(.*)$',s,re.M)[1]for t in ('_SrcBlend','_DstBlend','_Cutoff','_ZWrite','_Cull','_TransparentMode')};p=re.search(r'^    - _MainTex:\n.*guid: ([0-9a-f]+)',s,re.M)[1]
  mat[Path(n).stem]={'sourceMaterialSHA':sha(a),'sourceTextureAssetPath':paths[p],'sourceFields':f}
g=mesh_data(raw)['Body'];assert g['mat']==['Face','Translucent'];I=g['T'];uv=g['TU'];P=g['P'];tm=g['TM'];tex=np.asarray(Image.open(io.BytesIO(tx)).convert('RGBA'));cc=components(P,g['F'])[0];q=P[cc['rawVIndices']];center=(q.min(0)+q.max(0))/2;span=float(np.ptp(q,axis=0).max()*1.2);sz=384
def sample(p,yaw,mode):
 c=Camera(center,span,yaw,0,(sz,sz));xy=c(p)
 faces=np.flatnonzero(np.ones(len(I),bool)if mode=='all'else tm==(mode=='trans'))
 h,bb,dep=raster(xy,I[faces],c.size,one_sided=True);ok=h>=0;idx=np.full(h.shape,-1,int);idx[ok]=faces[h[ok]];t=np.einsum('ni,nij->nj',bb[ok],uv[idx[ok]])
 a=np.full((*ok.shape,4),[240,240,240,0],np.uint8);xx=np.clip(np.floor(t[:,0]*tex.shape[1]).astype(int),0,tex.shape[1]-1);yy=np.clip(np.floor((1-t[:,1])*tex.shape[0]).astype(int),0,tex.shape[0]-1);a[ok]=tex[yy,xx]
 return idx,dep,a
rows=[];panels=[]
for key in ('neutral','Option_Cheek1'):
 p=P if key=='neutral'else P+g['shapes'][key]
 for yaw in (0,45,-45):
  ix,d,a=sample(p,yaw,'all');io,do,o=sample(p,yaw,'opaque');it,dt,t=sample(p,yaw,'trans');vis=(it>=0)&(dt>do)
  al=t[...,3]/255;z=o[:,:,:3].copy();z[vis]=np.rint(t[vis,:3]*al[vis,None]+o[vis,:3]*(1-al[vis,None])).astype(np.uint8)
  # Source-only nearest-layer witness, not complete shader/render queue or multiple blend parity.
  delta=np.max(abs(a[:,:,:3].astype(int)-z.astype(int)),axis=2)
  panel=np.full((sz,sz,3),[240,240,240],np.uint8);panel[vis]=(np.array([220,65,130])*al[vis,None]+np.array([100,100,100])*(1-al[vis,None])).astype(np.uint8)
  rec={'sourceState':key,'yaw':yaw,'opaqueTriangles':int((tm==0).sum()),'translucentTriangles':int((tm==1).sum()),'sourceTransWinnerAheadOfOpaquePixels':int(vis.sum()),'sourceTransWinnerAlphaBelow128Pixels':int((vis&(al<.5)).sum()),'sourceTransWinnerAlphaStrictlyPartialPixels':int((vis&(al>0)&(al<1)).sum()),'sourceRGBNearestVsAlphaBlendPixelsDeltaGT10':int((delta>10).sum()),'maxRGBChannelDelta':int(delta.max())};rows.append(rec);panels.append((f'{key} / {yaw:+d}° actual material alpha support {rec["sourceTransWinnerAlphaStrictlyPartialPixels"]} px',[a[:,:,:3],z,panel]))
out={'sourceCC0SickFBXSHA':sha(raw),'sourceFaceAtlasRGBA_SHA':sha(tx),'sourceMaterialFields':mat,'nativeBodyVertices':len(P),'nativeBodyTriangles':len(I),'actualAtlasAlphaBelow128Texels':int((tex[:,:,3]<128).sum()),'actualNativeDevControl':'Option_Cheek1 (actual author stored endpoint, source qualification only)','actualNeutralAndDevViews':rows,'claim':'Nearest translucent fragment ahead of actual opaque source; ordinary RGB alpha-composite feasibility diagnostic, not complete multi-layer renderer or Unity/lilToon parity. No candidate/evaluation target rendered or fitted.'}
(D/'neutral-alpha-qualification.json').write_text(json.dumps(out,indent=2)+'\n')
im=Image.new('RGB',(946,87+len(panels)*314),'#edf1f6');dr=ImageDraw.Draw(im);font=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s);dr.text((10,10),'Actual CC0 Sick native face / artist RGBA material / dev-only cheek overlay',font=font(20),fill='#26384d')
for j,n in enumerate(('nearest opaque diagnostic','nearest layer alpha blend','visible translucent support')):dr.text((8+j*310,44),n,font=font(16),fill='#26384d')
for i,(n,ps)in enumerate(panels):
 y=78+i*314;dr.text((8,y),n,font=font(15),fill='#26384d')
 for j,x in enumerate(ps):
  k=Image.fromarray(x);k.thumbnail((300,290));im.paste(k,(8+j*310,y+24))
im.save(D/'actual-neutral-dev-alpha-board.jpg',quality=92)
print(json.dumps(out,indent=2));print('SHA',sha((D/'neutral-alpha-qualification.json').read_bytes()),sha((D/'actual-neutral-dev-alpha-board.jpg').read_bytes()))
