import os
#!/usr/bin/env python3
"""Prospective fixed-geometry portability evaluation, no fitting.
Consumes only frozen actual three-row stock-loader output + exact candidate
and protocol. All eight cameras fixed before render. Strict frozen gates.
"""
from pathlib import Path
import json,hashlib,struct,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_dilation,binary_erosion
D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(Path(__file__).resolve().parents[4]/'dist/face-semantic-study')))
P=Path(os.environ.get('ANIMAKE_Q10_PROTOCOL',str(Path(__file__).resolve().parents[4]/'researches/Q10/e1/portable-fidelity-protocol.json')));p=json.loads(P.read_text());S='continuous-portable-fidelity';fr=D/'continuous-fixed-shade-receipt.json';r=json.loads(fr.read_text());old=D/'continuous-face-features.glb';new=D/'continuous-portable-shade.glb'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(old)==p['baselineGlbSha256']and sha(new)==p['portableGlbSha256']and sha(fr)==p['fixedFieldSha256']
def parse(path):
 a=path.read_bytes();n,t=struct.unpack_from('<II',a,12);assert t==0x4E4F534A;j=json.loads(a[20:20+n]);o=20+n;nb,t=struct.unpack_from('<II',a,o);assert t==0x004E4942;return j,a[o+8:o+8+nb]
o,ob=parse(old);n,nb=parse(new);gates={}
gates['allOldAccessorsAndBinaryPrefixExact']=nb[:len(ob)]==ob and n['accessors'][:len(o['accessors'])]==o['accessors'] and n['bufferViews'][:len(o['bufferViews'])]==o['bufferViews'] and n['nodes']==o['nodes']
pp=o['meshes'][0]['primitives'][0];np1=n['meshes'][0]['primitives'][0];uvID=np1['attributes']['TEXCOORD_0'];uvA=n['accessors'][uvID];uvV=n['bufferViews'][uvA['bufferView']];uv=np.ndarray((uvA['count'],2),dtype='<f4',buffer=nb,offset=uvV.get('byteOffset',0)+uvA.get('byteOffset',0)).copy()
def arr(g,b,i,c):
 x=g['accessors'][i];z=g['bufferViews'][x['bufferView']];dt=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[x['componentType']])
 return np.ndarray((x['count'],c),dtype=dt,buffer=b,offset=z.get('byteOffset',0)+x.get('byteOffset',0),strides=(z.get('byteStride',c*dt.itemsize),dt.itemsize)).copy()
P0=arr(o,ob,pp['attributes']['POSITION'],3);I0=arr(o,ob,pp['indices'],1).reshape(-1,3);mat=n['materials'][pp['material']]
gates['skinOnlyAddedUVAndOpaqueUnlitMaterial']=np1['indices']==pp['indices']and {k:v for k,v in np1['attributes'].items()if k!='TEXCOORD_0'}==pp['attributes'] and len(n['accessors'])==len(o['accessors'])+1 and uvID==len(o['accessors']) and mat.get('alphaMode')=='OPAQUE'and 'KHR_materials_unlit'in mat.get('extensions',{}) and 'baseColorTexture'in mat['pbrMetallicRoughness']
gates['allOpticalMaterialsAndOtherMeshesExact']=n['meshes'][1:]==o['meshes'][1:] and all(n['materials'][i]==m for i,m in enumerate(o['materials'])if i!=pp['material'])and n['images'][:len(o['images'])]==o['images'] and n['textures'][:len(o['textures'])]==o['textures']
up=np.abs(np.arctan2(P0[:,0].astype(float),P0[:,2].astype(float)))/np.pi;Y=175-(P0[:,1].astype(float)-1.615)/(.414/350);expected=np.asarray(np.c_[up,np.clip((Y-40)/300,0,1)],np.float32)
gates['uvFiniteInRangeAndNoLargeAngularSpanOutsideLitCrown']=bool(np.isfinite(uv).all()and uv.min()>=0 and uv.max()<=1 and np.array_equal(uv,expected)and not np.any((np.ptp(uv[I0,0],axis=1)>.25)&(Y[I0].max(1)>120)))
im=Image.open(D/(S+'-actual.png')).convert('RGB');a=np.asarray(im);W,H=280,350;C=len(p['cameras']);assert im.size==(W*C,3*H)and a.std()>10
lit=np.array(r['colorsRGB']['lit']);shade=np.array(r['colorsRGB']['shade'])
def cl(rgb):return np.linalg.norm(rgb-shade,axis=1)<np.linalg.norm(rgb-lit,axis=1)
rows=[];err=[];outsideAll=True
for i,c in enumerate(p['cameras']):
 x=i*W;aa=a[:H,x:x+W].astype(int);bb=a[H:2*H,x:x+W].astype(int);ID=a[2*H:3*H,x:x+W]
 inside=binary_erosion((ID>250).all(2),iterations=1);outside=~binary_dilation((ID>0).any(2),iterations=1);assert np.any(inside)
 error=np.abs(aa[inside]-bb[inside]);err.append(error.ravel())
 outsideEqual=bool(np.array_equal(aa[outside],bb[outside]));outsideAll=outsideAll and outsideEqual
 rows.append({'camera':c,'interiorSkinPixels':int(inside.sum()),'rgbMAE':float(error.mean()),'rgbAbsP95':float(np.quantile(error,.95)),'rgbAbsMax':int(error.max()),'shadeClassAgreement':float((cl(aa[inside])==cl(bb[inside])).mean()),'outsideSkinInteriorPixels':int(outside.sum()),'outsideSkinInteriorAllBytesExact':outsideEqual})
th=p['gates'];agg=float(np.concatenate(err).mean())
gates['minInteriorSkinPixelsEachView']=all(x['interiorSkinPixels']>=th['minInteriorSkinPixelsEachView']for x in rows)
gates['maxRgbMAEEachView']=all(x['rgbMAE']<=th['maxRgbMAEEachView']for x in rows)
gates['maxRgbAbsP95EachView']=all(x['rgbAbsP95']<=th['maxRgbAbsP95EachView']for x in rows)
gates['minShadeClassAgreementEachView']=all(x['shadeClassAgreement']>=th['minShadeClassAgreementEachView']for x in rows)
gates['maxAggregateRgbMAE']=agg<=th['maxAggregateRgbMAE'];gates['outsideSkinInteriorAllPixelBytesExact']=outsideAll
board=Image.new('RGB',(W*4,H*4+116),(24,32,45));d=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',18);small=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',14)
for block in range(2):
 y=block*(2*H+58);d.text((10,y+2),'Analytical field on exact original GLB (not portable shader)',font=font,fill='white')
 d.text((10,y+H+30),'Ordinary GLTFLoader baked opaque skin texture, same geometry / camera',font=font,fill='white')
 for j in range(4):
  i=block*4+j;x=i*W;X=j*W;c=p['cameras'][i];d.text((X+6,y+22),f'yaw {c["yaw"]:+d} / pitch {c["pitch"]:+d}',font=small,fill='#c3d8ec')
  board.paste(im.crop((x,0,x+W,H)),(X,y+38));board.paste(im.crop((x,H,x+W,2*H)),(X,y+H+58))
board.save(D/(S+'-board.jpg'),quality=92)
out={'scope':p['scope'],'protocolSha256':sha(P),'baselineGlbSha256':sha(old),'portableGlbSha256':sha(new),'fieldReceiptSha256':sha(fr),'actualPngSha256':sha(D/(S+'-actual.png')),'boardSha256':sha(D/(S+'-board.jpg')),
'rows':rows,'aggregateRgbMAE':agg,'numericGates':{k:bool(v)for k,v in gates.items()},'allNumericGatesPass':bool(all(gates.values())),'visualGate':'pending independent actual paired review; no overall pass until checked'}
(D/(S+'-result.json')).write_text(json.dumps(out,indent=2)+'\n');print(out)
