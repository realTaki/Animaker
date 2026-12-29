"""Source-only actual original native ear neutral and one actual author dev rotation, ordinary RGB and true support."""
from qualify import *
from PIL import Image,ImageDraw,ImageFont
from io import BytesIO
from base.qa.render_views import Camera,raster
raw,clips,meta=source();g,ear,names,B,pp,L,J,w,rW,objects=rig(raw);neu,trans=parse_rotation_clip(clips['CE_00.anim'],True);dev=parse_rotation_clip(clips['CE03_wink.anim'])
pn,M=pose(ear,names,B,pp,L,J,w,{});pd,Md=pose(ear,names,B,pp,L,J,w,{k:unity_to_fbx(neu[k]).T@unity_to_fbx(dev[k])for k in neu})
with zipfile.ZipFile(Z)as z:
 tx=[z.read(next(n for n in z.namelist()if n.endswith('/'+f)))for f in ('EX3_Body1.png','EX3_hair.png')];tex=[np.asarray(Image.open(BytesIO(a)).convert('RGB'))for a in tx]
src=g['Body'];cs=components(src['P'],src['F']);ts=np.r_[0,np.cumsum([len(q)-2 for q in src['F']])];IDs=(0,2,3,5,8,9,13,14,17,18,31,34,35,52);ti=np.concatenate([np.concatenate([np.arange(ts[k],ts[k+1])for k in cs[i]['rawFaceIndices']])for i in IDs])
P=[src['P']];F=[src['T'][ti]];UV=[src['TU'][ti]];ma=[src['TM'][ti]];offset=len(src['P'])
for k in ('Hair_ahoge','Hair_back','Hair_front','Hair_side'):
 q=g[k];P.append(q['P']);F.append(q['T']+offset);UV.append(q['TU']);ma.append(np.ones(len(q['T']),int));offset+=len(q['P'])
P=np.vstack(P);F=np.vstack(F);UV=np.concatenate(UV);ma=np.concatenate(ma);nF=len(F);FF=np.vstack((F,ear['T']+len(P)));U=np.concatenate((UV,ear['TU']));MAT=np.r_[ma,np.ones(len(ear['T']),int)]
def render(p,y):
 Q=np.vstack((P,p));cam=Camera([0,1.34,.025],.36,y,0,(384,384));h,bc,dep=raster(cam(Q),FF,cam.size,one_sided=False);ok=h>=0;im=np.full((384,384,3),240,np.uint8)
 for k,t in enumerate(tex):
  v=ok&(MAT[np.maximum(h,0)]==k);uv=np.einsum('ni,nij->nj',bc[v],U[h[v]]);x=np.clip(np.floor(uv[:,0]*t.shape[1]).astype(int),0,t.shape[1]-1);z=np.clip(np.floor((1-uv[:,1])*t.shape[0]).astype(int),0,t.shape[0]-1);im[v]=t[z,x]
 return im,h>=nF
rows=[];im=Image.new('RGB',(4*310+16,61+4*337),'#edf1f6');d=ImageDraw.Draw(im);f=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s);d.text((8,9),'Actual native author animal-ear gesture (development only) | source-compatible rig',font=f(21),fill='#24394c')
for j,t in enumerate(('native bind neutral','author CE03 dev actual','neutral true ear visibility','dev true ear visibility')):d.text((8+j*310,41),t,font=f(15),fill='#24394c')
for i,y in enumerate((0,45,90,-90)):
 a,aa=render(pn,y);b,bb=render(pd,y);x=a.copy();x[aa]=[44,202,219];z=b.copy();z[bb]=[44,202,219]
 sa=np.any(a!=240,axis=2);sb=np.any(b!=240,axis=2)
 q={'yaw':y,'sourceNeutralVisibleActualEarPixels':int(aa.sum()),'sourceActualDevVisibleEarPixels':int(bb.sum()),'sourceOrdinaryRGBChangeGT4Pixels':int((np.max(abs(a.astype(int)-b.astype(int)),axis=2)>4).sum()),'sourceSilhouetteXORPixels':int((sa^sb).sum()),'sourceTrueEarVisibilityXORPixels':int((aa^bb).sum())};rows.append(q);d.text((8,64+i*337),f'{y:+d} actual source view | CE03 visible ear {bb.sum()} px',font=f(15),fill='#24394c')
 for j,z0 in enumerate((a,b,x,z)):
  p=Image.fromarray(z0);p.thumbnail((305,305));im.paste(p,(8+j*310,90+i*337))
im.save(D/'actual-source-ear-dev-board.jpg',quality=91)
o={'sourceRigQualificationSHA':sha((D/'source-rig-qualification.json').read_bytes()),'sourceActualDevClipSHA':sha(clips['CE03_wink.anim']),'sourceOnlyActualViews':rows,'actualSourceRawWeightNormalizationRowsGT1e3':int(np.sum(abs(rW.sum(1)-1)>1e-3)),'actualSourceRawWeightSumMinMax':[float(rW.sum(1).min()),float(rW.sum(1).max())],'actualSourceSourceTextureSHA':[sha(a)for a in tx],'actualNativeSelectedHostTriangles':nF,'actualBoardSHA':sha((D/'actual-source-ear-dev-board.jpg').read_bytes()),'scope':'Native author CE03 ear rotation-only development control maps through actual neutral verified relative local ZXY reflected convention and actual positive normalized FBX source weights. No PhysBone or Unity engine parity. Original native target other authored ear clips not rendered/fitted.'}
(D/'source-render-qualification.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o,indent=2));print('SHA',sha((D/'source-render-qualification.json').read_bytes()))
