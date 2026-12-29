"""Pure material-only export. Original source texture read only outside selected replacement support."""
from pathlib import Path
import sys,json,struct,time,copy,io,hashlib
import numpy as np
from PIL import Image
import native as n
repo,wd,src=map(Path,sys.argv[1:]);n.setup(repo)
cfg=json.load(open(wd/'config.json'));sel=json.load(open(wd/'selected.json'));fit=json.load(open(wd/'fit-result.json'));assert n.sha(src)==cfg['sourceSHA'];assert n.sha(wd/'estimates-private.npz')==fit['estimateSHA'];assert n.sha(wd/'sample-private.npz')==sel['sampleSHA']
T=time.monotonic();g=n.scene(src,texture=True);assert g['textureSHA']==cfg['textureSHA'];orig=g['texture'];z=np.load(wd/'sample-private.npz');est=np.load(wd/'estimates-private.npz');xy=z['xy'];chart=z['chart'];S=cfg['atlasSize'];pad=cfg['padding']
selected_roster=sel['selected'];selected=np.zeros((S,S),bool);owner=np.full((S,S),-1,int)
# same exact prior 76 chart bounds incl original padding; disallow overlap
for k in range(g['nc']):
 u=g['UV'][g['label']==k]*S
 if len(np.unique(u,axis=0))>1:
  x0,y0,x1,y1=n.rect(g,k,S)
 else:
  x0,y0=np.rint(u[0]-2).astype(int);x1,y1=x0+4,y0+4
 sl=np.s_[y0-pad:y1+pad,x0-pad:x1+pad]
 assert min(x0,y0)>=pad and max(x1,y1)<=S-pad and np.all(owner[sl]<0),(k,x0,y0,x1,y1)
 owner[sl]=k
 if k in selected_roster:selected[sl]=True
rows={}
for arm in 'ABC':
 img=orig.copy()
 for c in sel['charts']:
  k=c['chart'];x0,y0,x1,y1=c['rect'];m=chart==k
  patch=np.zeros((y1-y0,x1-x0,3),np.uint8);x=xy[m,0]-x0;y=xy[m,1]-y0
  assert len(x)==patch.shape[0]*patch.shape[1];patch[y,x]=est[arm][m]
  img[y0-pad:y1+pad,x0-pad:x1+pad]=np.pad(patch,((pad,pad),(pad,pad),(0,0)),mode='edge')
 assert np.array_equal(img[~selected],orig[~selected])
 tex=io.BytesIO();Image.fromarray(img).save(tex,format='PNG',optimize=False,compress_level=6);raw=tex.getvalue()
 doc=copy.deepcopy(g['m'].doc);buf=bytearray(g['m'].file.bin);buf.extend(b'\0'*(-len(buf)%4));off=len(buf);buf.extend(raw);buf.extend(b'\0'*(-len(buf)%4))
 vi=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':len(raw)})
 ii=len(doc['images']);doc['images'].append({'bufferView':vi,'mimeType':'image/png','name':'view-pigment '+arm})
 ti=len(doc['textures']);tx=copy.deepcopy(doc['textures'][g['textureIndex']]);tx['source']=ii;doc['textures'].append(tx)
 doc['materials'][g['materialIndex']]['pbrMetallicRoughness']['baseColorTexture']['index']=ti
 doc['buffers'][0]['byteLength']=len(buf);j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4)
 data=struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(buf),len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf
 p=wd/f'{arm}-actual.glb';assert not p.exists();p.write_bytes(data)
 # Real independent decoder sees exact old native arrays/rig/material unchanged.
 m=n.scene(p,texture=True);o=g['m'];q=m['m']
 assert q.file.bin[:len(o.file.bin)]==o.file.bin
 for k in ('nodes','meshes','accessors','skins','animations','scenes','samplers'):
  assert o.doc.get(k)==q.doc.get(k),k
 for k in ('images','textures','bufferViews'):assert o.doc[k]==q.doc[k][:len(o.doc[k])]
 om=copy.deepcopy(o.doc['materials']);nm=copy.deepcopy(q.doc['materials']);nm[g['materialIndex']]['pbrMetallicRoughness']['baseColorTexture']['index']=g['textureIndex'];assert om==nm
 assert np.array_equal(m['texture'],img)and np.array_equal(m['texture'][~selected],orig[~selected])
 assert np.array_equal(m['P'],g['P'])and np.array_equal(m['F'],g['F'])
 rows[arm]={'nativeGLBSHA':n.sha(p),'actualImageSHA':hashlib.sha256(raw).hexdigest(),'selectedPaddedTexels':int(selected.sum()),'allOtherAtlasPixelsExact':True,'actualDecodedTextureExact':True,'allNativeGeometryRigClipsAndOtherMaterialsExact':True}
rec={'scope':'Same exact original native geometry/UV/rig/scene/material parameters, append image/texture and change only hair baseColor texture index. Source bitmap used only to preserve unrelated chart pixels. Selected padded region entirely replaced from training color estimates.','sourceSHA':n.sha(src),'fitSHA':n.sha(wd/'fit-result.json'),'estimateSHA':fit['estimateSHA'],'atlasPx':S,'actualHairV':len(g['hairP']),'actualHairT':len(g['hairF']),'arms':rows,'elapsedSeconds':time.monotonic()-T}
(wd/'export-result.json').write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n');print(rec,flush=True)
