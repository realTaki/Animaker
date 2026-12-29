"""Local actual source sailor neckline repair. Preserve corrected shoulders,
cuffs, all original triangles, UV, joints/weights, morph/clip arrays. Only
actual front upper blouse rows adjusted to measured visible neck opening,
supported against actual native body skin; source palette fixed rest pigment."""
from pathlib import Path
import sys,json,copy,struct,time,hashlib
import numpy as np
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
from eye_contract import front_depth
T=time.monotonic();source=Path(sys.argv[1]);out=Path(sys.argv[2]);m=PosedGLB(source);doc=copy.deepcopy(m.doc);buf=bytearray(m.file.bin)
def add(arr,typ,ct=5126,bounds=False):
 a=np.ascontiguousarray(arr,dtype={5126:'<f4',5125:'<u4'}[ct]);buf.extend(b'\0'*(-len(buf)%4));o=len(buf);b=a.tobytes();buf.extend(b);v=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=o,byteLength=len(b),target=34962));d=dict(bufferView=v,componentType=ct,count=len(a),type=typ)
 if bounds:d.update(min=a.reshape(len(a),-1).min(0).tolist(),max=a.reshape(len(a),-1).max(0).tolist())
 i=len(doc['accessors']);doc['accessors'].append(d);return i
def get(n):return next(x for x in m.surfaces()if x[2]==n)
def attrs(r):return {k:m.array(v)for k,v in r[3]['attributes'].items()}
def pr(r):return doc['meshes'][doc['nodes'][r[0]]['mesh']]['primitives'][r[1]]
def normals(p,f):
 q=p[f];n=np.zeros_like(p);a=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
 for k in range(3):np.add.at(n,f[:,k],a)
 return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20)
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
# Exact actual native body skin support after preserved head-neck cap repair.
skin=get('skin.shared-body-field/0');sa=attrs(skin);SP=sa['POSITION'];SI=m.array(skin[3]['indices']).reshape(-1,3)
r=get('sailor-blouse.woven-body/0');a=attrs(r);P=a['POSITION'].astype(float);I=m.array(r[3]['indices']).reshape(-1,3)
assert len(P)==9*32 and len(I)==512
Q=P.copy();rows=Q.reshape(9,32,3);p0=rows.copy()
# Source actual visible opening f0 skin extends to raw y340 (~1.2744m),
# x337–393 (~82.6mm width), center x~365. Top ring front central target
# drives neckline; neighboring rows follow a continuous monotone transition.
for k,shift in [(6,-.002),(7,-.013),(8,-.025)]:
 x=rows[k,:,0];z=rows[k,:,2];w=smooth((z-.005)/.019)*np.exp(-((np.abs(x)/.061)**4))
 rows[k,:,1]+=shift*w
 # Seat moved front fabric on actual existing torso triangles with small
 # positive shirt clearance only at selected visible neckline vertices.
 hit=front_depth(SP,SI,rows[k,:,:2]);sel=(w>.015)&np.isfinite(hit)
 rows[k,sel,2]=np.maximum(rows[k,sel,2],hit[sel]+.0028*w[sel])
Q=rows.reshape(-1,3);changed=np.any(np.abs(Q-P)>1e-12,axis=1)
N=normals(Q,I);N0=a['NORMAL'].copy();affected=np.zeros(len(P),bool);affected[np.unique(I[np.any(changed[I],axis=1)])]=True;N0[affected]=N[affected]
pr(r)['attributes']['POSITION']=add(Q,'VEC3',bounds=True);pr(r)['attributes']['NORMAL']=add(N0,'VEC3')
# Exact source palette skin, no light-dependent hue screen adjustment. Pale
# body skin and true rest-world neck shadow field; skin/hands/legs geometry,
# original UV and animation bytes unchanged. Existing source clothing kept.
pal=json.loads((D/'source-palette-and-profile.json').read_text())
def linear(c):
 v=np.asarray(c,float)/255;return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
matid=skin[3]['material'];M=doc['materials'][matid];assert M.get('name')=='skin',M.get('name')
M['pbrMetallicRoughness']['baseColorFactor']=[*linear(pal['legsSkin']),1.];M['extensions']={'KHR_materials_unlit':{}}
if 'KHR_materials_unlit' not in doc.setdefault('extensionsUsed',[]):doc['extensionsUsed'].append('KHR_materials_unlit')
changes=[]
for n,k,name,prim in m.surfaces():
 if prim.get('material')!=matid:continue
 x=attrs((n,k,name,prim));p=x['POSITION'];normal=x['NORMAL']
 # very modest fixed form tone ratio from source observed neck shadow;
 # positive neutral source leg palette elsewhere, no camera frame warp.
 C=np.ones((len(p),3));dark=linear(pal['neckShade'])/linear(pal['legsSkin'])
 if name.startswith('skin.shared-body-field'):
  # Source actual f0 neck/clavicle pale bottom and warm pink upper neck.
  w=smooth((p[:,1]-1.263)/.057)*smooth((p[:,2]+.004)/.035)
  C=(1-w[:,None]*.72)*C+.72*w[:,None]*dark
 else:
  w=.08*np.clip((-normal[:,2]-.1)/.7,0,1);C=(1-w[:,None])*C+w[:,None]*dark
 assert 'COLOR_0'not in x
 pr((n,k,name,prim))['attributes']['COLOR_0']=add(C,'VEC3');changes.append({'name':name,'rows':len(p)})
buf.extend(b'\0'*(-len(buf)%4));doc['buffers'][0]['byteLength']=len(buf);j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*(-len(j)%4);out.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(buf),len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
new=PosedGLB(out);ss={name:prim for _,__,name,prim in new.surfaces()}
for n,k,name,prim in m.surfaces():
 pp=ss[name];assert np.array_equal(m.array(prim['indices']),new.array(pp['indices']))
 for key,i in prim['attributes'].items():
  if name==r[2] and key in ('POSITION','NORMAL'):continue
  assert np.array_equal(m.array(i),new.array(pp['attributes'][key])),(name,key)
assert m.doc['animations']==new.doc['animations'];assert m.doc['skins']==new.doc['skins'];assert bytes(new.file.bin[:len(m.file.bin)])==bytes(m.file.bin)
q={'sourceSHA256':hashlib.sha256(source.read_bytes()).hexdigest(),'candidateSHA256':hashlib.sha256(out.read_bytes()).hexdigest(),'actualObservedNecklineSourceF0':{'skinVisibleBottomRawY':340,'skinWidthRawX':[337,393],'targetCentralFrontY_M':1.2744},'changedBlousePositionRows':int(changed.sum()),'changedBlouseNormalRows':int(affected.sum()),'maxDeltaMM':float(np.max(np.linalg.norm(Q-P,axis=1))*1000),'originalBlouseTopY':float(P.reshape(9,32,3)[8,0,1]),'newBlouseTopY':float(Q.reshape(9,32,3)[8,0,1]),'sameAllNativeIndicesWeightsUVAnimations':True,'bodySourcePaleColorOnly':changes,'seconds':time.monotonic()-T}
out.with_suffix('.neckline.json').write_text(json.dumps(q,indent=2)+'\n');print(q,flush=True)
