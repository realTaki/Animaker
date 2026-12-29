"""Actual native natural asymmetrical accessories and signed actual views; no manufactured mirror target or inference."""
from pathlib import Path
import sys,zipfile,io,json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
import os
R=Path(os.environ['ANIMAKE_Q1E9_REPO']);S=Path(os.environ['ANIMAKE_Q1E9_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q1E9_DEPS'],str(R)]
from donor_probe import patch_assets,mesh_data,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;sha=lambda b:hashlib.sha256(b).hexdigest();raw=patch_assets()[0]['PC_akane.fbx'];assert sha(raw)=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
g=mesh_data(raw);names=('EX3_Body1.png','EX3_hair.png','EX3_clothes.png','EX3_Body2(SiroinoSotai).png','C_undertights.png')
with zipfile.ZipFile(S/'private/akane_ver1.0.zip')as z:tw=[z.read(next(n for n in z.namelist()if n.endswith('/'+f)))for f in names]
tx=[np.asarray(Image.open(io.BytesIO(b)).convert('RGB'))for b in tw]
# Prior actual selected neutral head from e20, original exact component list.
IDS=[0,2,3,5,8,9,13,14,17,18,31,34,35,52];src=g['Body'];cc=components(src['P'],src['F']);ts=np.r_[0,np.cumsum([len(q)-2 for q in src['F']])];tri=np.concatenate([np.concatenate([np.arange(ts[k],ts[k+1])for k in cc[i]['rawFaceIndices']])for i in IDS])
def combine(parts):
 P=[];F=[];UV=[];mat=[];owner=[];start=0
 for name,ti0,texmap,mark in parts:
  z=g[name];ti=np.arange(len(z['T']))if ti0 is None else ti0;P.append(z['P']);F.append(z['T'][ti]+start);UV.append(z['TU'][ti]);mat.append(np.asarray(texmap)[z['TM'][ti]]);owner.append(np.full(len(ti),mark));start+=len(z['P'])
 return np.vstack(P),np.vstack(F),np.concatenate(UV),np.concatenate(mat),np.concatenate(owner)
head=combine([('Body',tri,[0,1],0)]+[(k,None,[1],0)for k in ('Hair_ahoge','Hair_back','Hair_front','Hair_side','dog_ear')]+[('C_hairpin',None,[2],1)])
leg=combine([('SiroinoSotai_PC',None,[3],0),('C_inner',None,[4],0)]+[(k,None,[2],0)for k in ('C_armcover','C_jacket','C_legcover','C_sandal','C_seal','C_underwear')]+[('C_legring',None,[2],1)])
def render(obj,yaw,center,span,n=384):
 P,F,U,M,O=obj;cam=Camera(center,span,yaw,0,(n,n));xy=cam(P);h,bc,dep=raster(xy,F,cam.size,one_sided=False);ok=h>=0;owner=np.full(h.shape,-1,int);owner[ok]=O[h[ok]];im=np.full((n,n,3),240,np.uint8)
 for k,x in enumerate(tx):
  v=ok&(M[np.maximum(h,0)]==k);uv=np.einsum('ni,nij->nj',bc[v],U[h[v]]);xx=np.clip(np.floor(uv[:,0]*x.shape[1]).astype(int),0,x.shape[1]-1);yy=np.clip(np.floor((1-uv[:,1])*x.shape[0]).astype(int),0,x.shape[0]-1);im[v]=x[yy,xx]
 return im,owner
views=(0,-45,45,-75,75,-135,135,180);rows=[];panels=[]
for name,obj,center,span in [('nativeHairpin',head,[0,1.33,.035],.35),('nativeLegRing',leg,[0,.61,.02],.36)]:
 ims=[]
 for y in views:
  im,own=render(obj,y,center,span);m=own==1;pix=im[m];Y,X=np.nonzero(m);q={'yaw':y,'actualSourceMarkerPixels':len(X),'visibleSourceMarkerBBoxXYXY':[int(X.min()),int(Y.min()),int(X.max()),int(Y.max())]if len(X)else None,'actualSourceMarkerCentroidXY':[float(X.mean()),float(Y.mean())]if len(X)else None,'sourceMarkerRGBPercentiles':np.percentile(pix,[0,10,50,90,100],axis=0).tolist()if len(pix)else None}
  ims.append((im,own,q))
 for i,(im,own,q)in enumerate(ims):
  # Marker source-owner labels only for source qualification, not proposed input.
  m=own==1;z=im.copy();z[m]=[56,217,214];panels.append((f'{name} {views[i]:+d}° / visible source marker {m.sum()} px',[im,z]))
  rows.append({'sourceNaturalAccessory':name,**q})
out={'actualSourceFBXSHA':sha(raw),'sourceTextureSHA':[sha(x)for x in tw],'actualNativeAccessoryPositions':{k:{'nativeV':len(g[k]['P']),'nativeT':len(g[k]['T']),'nativeBoundsM':[g[k]['P'].min(0).tolist(),g[k]['P'].max(0).tolist()]}for k in ('C_hairpin','C_legring')},'actualNativeRenders':rows,'noCandidateOrArtificialReflection':True,'scope':'Actual authentic source native head-hair-pin and fully dressed body ring source-only actual yaws. Marker owner labels only source qualification, no target mirror/distortion.'}
# Compact board 4 views each selected, original source ordinary RGB and its actual marker owner qualification overlay.
im=Image.new('RGB',(4*280+16,75+8*280),'#edf1f6');d=ImageDraw.Draw(im);font=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s);d.text((8,9),'Actual native asymmetric hairpin & leg ring | naturally opposite camera views',font=font(21),fill='#24394c')
for j,t in enumerate(('front actual','left-oblique actual','right-oblique actual','back actual')):d.text((8+j*280,41),t,font=font(15),fill='#24394c')
# 2 types, two rows each (RGB/owner). Keep smaller height.
im=Image.new('RGB',(4*280+16,75+4*306),'#edf1f6');d=ImageDraw.Draw(im);d.text((8,9),'Actual native asymmetric hairpin & leg ring | naturally opposite camera views',font=font(21),fill='#24394c')
for j,t in enumerate(('front actual','-45 actual','+45 actual','180 actual')):d.text((8+j*280,41),t,font=font(15),fill='#24394c')
for typ in range(2):
 for j,i in enumerate((0,1,2,7)):
  t,ps=panels[typ*8+i]
  for k,p in enumerate(ps):
   y=72+(typ*2+k)*306;d.text((8+j*280,y),t,font=font(12),fill='#24394c');q=Image.fromarray(p);q.thumbnail((272,278));im.paste(q,(8+j*280,y+22))
im.save(D/'actual-native-side-accessory-board.jpg',quality=90);out['actualBoardSHA']=sha((D/'actual-native-side-accessory-board.jpg').read_bytes());(D/'source-only-qualification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2));print('SHA',sha((D/'source-only-qualification.json').read_bytes()),out['actualBoardSHA'])
