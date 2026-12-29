"""Actual CC0 Akane native fitted garment and underlying body observational source-only scout. No inverse candidate."""
from pathlib import Path
import sys,zipfile,tarfile,io,json,hashlib,re
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import os
R=Path(os.environ['ANIMAKE_Q9E48_REPO']);S=Path(os.environ['ANIMAKE_Q9E48_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q9E48_DEPS'],str(R)]
from donor_probe import patch_assets,mesh_data,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;sha=lambda b:hashlib.sha256(b).hexdigest()
raw=patch_assets()[0]['PC_akane.fbx'];assert sha(raw)=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926';g=mesh_data(raw)
b=g['SiroinoSotai_PC'];c=g['C_inner'];cc=components(c['P'],c['F'])[0];ids=cc['rawVIndices'];ti=np.flatnonzero(np.isin(c['T'],ids).all(1));assert len(ti)==3506 and len(ids)==1814
P=np.vstack((b['P'],c['P'][ids]));F=np.vstack((b['T'],np.searchsorted(ids,c['T'][ti])+len(b['P'])));UV=np.concatenate((b['TU'],c['TU'][ti]));owner=np.r_[np.zeros(len(b['T']),int),np.ones(len(ti),int)]
source_keys=['Chest_L','Chest_M','Chest_Slim','Spine_L','Spine_M','Shoulder_Slim','UpperArm_L'];ds={k:np.vstack((b['shapes'][k],c['shapes'][k][ids]))for k in source_keys}
with zipfile.ZipFile(S/'private/akane_ver1.0.zip')as z:
 tx=[z.read(next(n for n in z.namelist()if n.endswith('/'+f)))for f in ('EX3_Body2(SiroinoSotai).png','C_undertights.png')];tex=[np.asarray(Image.open(io.BytesIO(a)).convert('RGB'))for a in tx]
 # Authentic material source bindings. No Unity shader/runtime claims.
 paths={};assets={}
 with z.open(next(n for n in z.namelist()if n.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
  for m in t:
   if not m.isfile():continue
   k,_,ext=m.name.partition('/')
   if ext=='pathname'and m.size<4096:paths[k]=t.extractfile(m).read().decode(errors='replace')
   if ext=='asset'and 0<m.size<100000:
    q=t.extractfile(m).read()
    if q.startswith(b'%YAML')and b'Material:'in q:assets[k]=q
 mat={}
 for k,v in paths.items():
  if v.endswith(('E4_body2.mat','E4_Regulation.mat')):
   q=assets[k];s=q.decode(errors='replace');a=re.search(r'^    - _MainTex:\n.*guid: ([0-9a-f]+)',s,re.M)
   mat[v.split('/')[-1]]={'sourceMaterialSHA':sha(q),'sourceTextureAsset':paths.get(a[1],'')if a else None}
center=[0,.95,.025];span=.52;n=384
def render(Q,yaw):
 cam=Camera(center,span,yaw,0,(n,n));p=cam(Q);h,bc,dep=raster(p,F,cam.size,one_sided=False);ok=h>=0
 own=np.full(h.shape,-1,int);own[ok]=owner[h[ok]];im=np.full((n,n,3),240,np.uint8)
 for k,x in enumerate(tex):
  v=own==k;uv=np.einsum('ni,nij->nj',bc[v],UV[h[v]]);xx=np.clip(np.floor(uv[:,0]*x.shape[1]).astype(int),0,x.shape[1]-1);yy=np.clip(np.floor((1-uv[:,1])*x.shape[0]).astype(int),0,x.shape[0]-1);im[v]=x[yy,xx]
 return im,own
def classify(im):
 q=im.astype(np.int16);bg=np.all(q==240,axis=2);skin=(q[:,:,0]>=155)&(q[:,:,0]-q[:,:,2]>=9)&(q[:,:,0]-q[:,:,1]>=3)&~bg;cloth=(q.max(2)<=145)&~bg
 return skin,cloth
def measure(x,t):
 return {'pixels':int(x.sum()),'precision':float((x&t).sum()/x.sum())if x.any()else None,'recall':float((x&t).sum()/t.sum())if t.any()else None}
def iou(a,b):return float((a&b).sum()/(a|b).sum())if (a|b).any()else 1.
rows=[];images=[]
for yaw in (0,45,90):
 im0,o0=render(P,yaw);imd,od=render(P+ds['Chest_L'],yaw);s0,c0=classify(im0);sd,cd=classify(imd)
 # Qualify actual neutral/development-only source cue, actual raw RGB only used by prospective estimator.
 q0={'skin':measure(s0,o0==0),'garment':measure(c0,o0==1)}
 qd={'skin':measure(sd,od==0),'garment':measure(cd,od==1)}
 # Source owner truth only for scout qualification, not planned target input.
 rec={'yaw':yaw,'neutralActualVisibleOwnerPixels':[(int((o0==j).sum()))for j in (0,1)],'actualNeutralOrdinaryRGBcueReadback':q0,'actualDevelopmentChestL_RGBcueReadback':qd,'actualDevelopmentSkinMaskIoU':iou(s0,sd),'actualDevelopmentGarmentMaskIoU':iou(c0,cd),'actualDevelopmentTrueSkinOwnerIoU':iou(o0==0,od==0),'actualDevelopmentTrueGarmentOwnerIoU':iou(o0==1,od==1),'actualDevelopmentRGBChangedPixels':int(np.sum(np.max(abs(im0.astype(int)-imd.astype(int)),axis=2)>=4))}
 rows.append(rec);pan=np.full_like(im0,240);pan[s0]=[225,157,124];pan[c0]=[49,80,150];pan2=np.full_like(imd,240);pan2[sd]=[225,157,124];pan2[cd]=[49,80,150];images.append((yaw,[im0,imd,pan,pan2]))
rec={'nativeSourceFBXSHA':sha(raw),'actualSourceTextureSHA':[sha(a)for a in tx],'actualOriginalSourceMaterialBindings':mat,'bodyNativeV':len(b['P']),'bodyNativeT':len(b['T']),'torsoNativeV':len(ids),'torsoNativeT':len(ti),'knownSourceNeutralCameraCenterM':center,'knownSourceNeutralCameraSpanM':span,'actualDevOnlyShape':'Chest_L actual authored key +1, source prior only','nativeSharedShapePrior':{k:{'bodyActiveV':int(np.sum(np.linalg.norm(ds[k][:len(b['P'])],axis=1)>1e-7)),'bodyMaxMM':float(np.linalg.norm(ds[k][:len(b['P'])],axis=1).max()*1000),'garmentActiveV':int(np.sum(np.linalg.norm(ds[k][len(b['P']):],axis=1)>1e-7)),'garmentMaxMM':float(np.linalg.norm(ds[k][len(b['P']):],axis=1).max()*1000)}for k in source_keys},'sourceOnlyNeutralAndDevRows':rows,'fitOrEvaluationTargetRendered':False,'scope':'Actual CC0 original body+selected fitted torso as observed assembled source, unlit ordinary texture diagnostic and fixed analytical RGB color cue; original gloves excluded Q9/e6. No arbitrary clothing/body or original engine parity claim.'}
img=Image.new('RGB',(4*302+16,64+3*332),'#e9eef2');d=ImageDraw.Draw(img);f=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s);d.text((8,8),'Actual Akane native fitted torso: source-only visible skin and garment cue',font=f(21),fill='#24394c')
for j,t in enumerate(('neutral RGB','native dev Chest_L RGB','neutral observed RGB classes','dev observed RGB classes')):d.text((8+j*302,41),t,font=f(15),fill='#24394c')
for i,(y,ps)in enumerate(images):
 d.text((8,66+i*332),f'{y:+d} degrees actual fixed view, warm skin / blue garment',font=f(15),fill='#24394c')
 for j,a in enumerate(ps):
  v=Image.fromarray(a);v.thumbnail((296,300));img.paste(v,(8+j*302,89+i*332))
img.save(D/'actual-neutral-dev-clothed-board.jpg',quality=91);rec['actualBoardSHA']=sha((D/'actual-neutral-dev-clothed-board.jpg').read_bytes());(D/'source-only-qualification.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2));print('SHA',sha((D/'source-only-qualification.json').read_bytes()),rec['actualBoardSHA'])
