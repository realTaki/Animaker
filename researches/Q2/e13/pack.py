"""Portable regular GLB with actual component meshes and standard native
weight animations. Original owned role pigment/shape preserved where unchanged."""
from pathlib import Path
import json,struct,io,hashlib,os
import numpy as np
from PIL import Image
from glb_io import GLB
from anatomy import SOURCE
D=Path(__file__).parent
A=Path(os.environ.get('E13_A_GLB','/workspace/animaker-manju-model62/dist/manju-study/baseline.glb'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lin(x):
 a=np.asarray(x,float)/255.;return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def unit(n):return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-20)
def normals(p,f):
 t=p[f];a=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.zeros_like(p)
 for k in range(3):np.add.at(n,f[:,k],a)
 return unit(n)
class Writer:
 def __init__(self):
  self.b=bytearray();self.j={'asset':{'version':'2.0','generator':'Animake Manju original modular native bare-head and actual independent anatomy'},'scenes':[{'nodes':[]}],'scene':0,'nodes':[],'meshes':[],'accessors':[],'bufferViews':[],'buffers':[{}],'materials':[],'animations':[]}
 def put(self,v,kind,component=5126,target=None):
  d={5126:'<f4',5125:'<u4'}[component];a=np.ascontiguousarray(v,dtype=d);self.b.extend(b'\0'*(-len(self.b)%4));off=len(self.b);self.b.extend(a.tobytes());bv={'buffer':0,'byteOffset':off,'byteLength':a.nbytes}
  if target:bv['target']=target
  self.j['bufferViews'].append(bv);n=a.reshape(len(a),-1)
  q={'bufferView':len(self.j['bufferViews'])-1,'componentType':component,'count':len(a),'type':kind,'min':n.min(0).tolist(),'max':n.max(0).tolist()};self.j['accessors'].append(q);return len(self.j['accessors'])-1
 def image(self,b):
  self.b.extend(b'\0'*(-len(self.b)%4));off=len(self.b);self.b.extend(b);self.j['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':len(b)})
  return {'bufferView':len(self.j['bufferViews'])-1,'mimeType':'image/png'}
 def node(self,n,pr):
  if isinstance(pr,dict):pr=[pr]
  i=len(self.j['nodes']);self.j['nodes'].append({'name':n,'mesh':len(self.j['meshes'])});m={'name':n,'primitives':pr}
  if any('targets' in x for x in pr):m['weights']=[0.]*4;m['extras']={'targetNames':['blinkHalf','blinkNear','mouthSmall','mouthWide']}
  self.j['meshes'].append(m);self.j['scenes'][0]['nodes'].append(i);return i
 def write(self,path):
  self.b.extend(b'\0'*(-len(self.b)%4));self.j['buffers'][0]['byteLength']=len(self.b);j=json.dumps(self.j,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
  Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(j)+len(self.b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(self.b),0x004e4942)+self.b)
def rawimage(g,j):
 x=g.j['bufferViews'][g.j['images'][j]['bufferView']];return bytes(g.b[x.get('byteOffset',0):x.get('byteOffset',0)+x['byteLength']])
def skin_clean(img):
 im=np.array(Image.open(io.BytesIO(img)).convert('RGB'));h,w=im.shape[:2];y,x=np.indices((h,w));X=abs(.9*x/(w-1)-.45);Y=1-y/(h-1)
 clean=np.zeros(im.shape,float);clean[:]=[250,217,201]
 def blend(col,t): 
  nonlocal clean;t=np.clip(t,0,1)[...,None];clean=clean*(1-t)+np.asarray(col)*t
 blend([238,156,151],.33*np.exp(-((X-.19)/.09)**2-((Y-.245)/.041)**2))
 blend([240,168,154],.45*np.exp(-(X/.033)**2-((Y-.235)/.032)**2))
 # Exact original neutral procedural mouth ink support only; all other
 # original role fixed pigment texels byte-exact.
 my=.114+.002*np.exp(-(X/.013)**2);wid=.0012*np.maximum(0,1-(X/.019)**2);sel=(X<=.019)&(abs(Y-my)<wid+1e-12)
 p=im.copy();p[sel]=np.uint8(np.clip(clean[sel],0,255));b=io.BytesIO();Image.fromarray(p).save(b,format='PNG')
 return b.getvalue(),int(np.any(im!=p,2).sum())
def make_B():
 source=GLB(SOURCE/'native-complete-head.glb');oldA=GLB(A)
 assert sha(SOURCE/'native-complete-head.glb')=='8b5215bf51d5339b953f0c3cfb18967c289df828c81cb9e21ef8aa1dae9835fe' and sha(A)=='bb2fb4fe3984f2419f7bbef62568c39b30a0d54bcc6c86a0d5d8a37462eb4de2'
 z=np.load(D/'B-anatomy.npz');P=z['P'].astype(float);M=z['M'].astype(float);parts=json.loads((D/'B-parts.json').read_text())['parts'];Pold=np.load(SOURCE/'complete.npz')['P'].astype('float32')
 oldF=[np.load(SOURCE/'complete.npz')[k].astype(int)for k in ('S','C','E0','E1','R','K','A','B')]
 w=Writer();skin,changed=skin_clean(rawimage(source,0));w.j['images']=[w.image(skin),w.image(rawimage(source,1))];w.j['textures']=source.j['textures'];w.j['samplers']=source.j['samplers'];w.j['materials']=source.j['materials'].copy()
 materials={'skin':0,'optic':1,'rear':2,'ear':3}
 for n,c in [('sclera',[247,235,236]),('lip',[154,78,81]),('cavity',[71,31,43]),('teeth',[244,230,216]),('tongue',[188,86,111]),('lid',[255,255,255])]:
  materials[n]=len(w.j['materials']);w.j['materials'].append({'name':'actual '+n,'pbrMetallicRoughness':{'baseColorFactor':[*lin(c).tolist(),1.],'metallicFactor':0,'roughnessFactor':.9}})
 morphNodes=[];packed={};originalCount=0
 def primitive(b):
  name=b['name'];f=z[name];ids=np.unique(f);mp=np.full(len(P),-1,int);mp[ids]=np.arange(len(ids));ix=mp[f];p=P[ids];baseGeom=normals(p,ix);N=baseGeom.copy();at={};kind=b['material'];j=b['originalNode']
  # Original stored normals/UV/color exact for unchanged rows; where
  # mouth exterior cut changed support use geometric normal only on affected
  # triangle neighborhood, preserve all outer shared cranial normals.
  if j>=0:
   pr=source.prim(j);oldids=np.unique(oldF[j]);n=source.arr(pr['attributes']['NORMAL']);lookup={int(x):k for k,x in enumerate(oldids)}
   valid=np.array([int(x)in lookup for x in ids]);ii=np.array([lookup[int(x)]for x in ids[valid]])
   N[valid]=n[ii]
   if j==0:
    oldset={tuple(f0)for f0 in oldF[0]};changedfaces=np.array([tuple(x)not in oldset for x in f]);affected=np.unique(f[changedfaces]);a=np.isin(ids,affected);N[a]=baseGeom[a]
   if 'COLOR_0' in pr['attributes']:
    assert valid.all();at['COLOR_0']=w.put(source.arr(pr['attributes']['COLOR_0'])[ii],'VEC3',target=34962)
  # Lid membrane pigment authored on the actually moving surface. Dark
  # soft line only inner upper row, not an opaque black panel. Rest rim
  # still carries previous narrow fixed eye crease on orbital skin.
  if name.startswith('lid_wall_'):
   rows=z['lidRRows' if name.endswith('_R') else 'lidLRows'];rg=P[rows[0]];x=rg[:,0];a=np.argmin(x);b0=np.argmax(x);line=rg[a,1]+(rg[b0,1]-rg[a,1])*(x-x[a])/(x[b0]-x[a]);upper=(rg[:,1]-line)>1e-5
   col=np.tile(lin([250,217,201]),(len(ids),1));dark=lin([63,31,41]);light=lin([231,166,160])
   for k,r in enumerate(rows):
    for c,v in enumerate(r):
     if int(v)>=len(mp) or mp[v]<0:continue
     i0=mp[v];t=k/(len(rows)-1)
     col[i0]=lin([250,217,201])*(1-.10*t)+light*(.10*t)
     if k==len(rows)-1 and upper[c]:col[i0]=dark
     elif k==len(rows)-1:col[i0]=lin([169,91,89])
   at['COLOR_0']=w.put(col,'VEC3',target=34962);kind='lid'
  if kind=='skin':
   uv=np.c_[(p[:,0]+.45)/.9,1-p[:,1]];at['TEXCOORD_0']=w.put(np.clip(uv,0,1),'VEC2',target=34962)
  elif kind=='optic':
   uv=np.c_[(abs(p[:,0])-.07)/.26,(.43-p[:,1])/.20];at['TEXCOORD_0']=w.put(np.clip(uv,0,1),'VEC2',target=34962)
  at['POSITION']=w.put(p,'VEC3',target=34962);at['NORMAL']=w.put(N,'VEC3',target=34962)
  pr={'attributes':at,'indices':w.put(ix.ravel(),'SCALAR',5125,34963),'material':materials[kind],'mode':4}
  if np.any(M[:,ids]!=P[ids]):
   pr['targets']=[]
   for q in M:
    d=q[ids]-p;newN=normals(q[ids],ix);delta=unit(N+(newN-baseGeom))-N
    zero=(np.linalg.norm(d,axis=1)==0)&(np.linalg.norm(newN-baseGeom,axis=1)<1e-12);delta[zero]=0
    pr['targets'].append({'POSITION':w.put(d,'VEC3',target=34962),'NORMAL':w.put(delta,'VEC3',target=34962)})
  return pr
 for b in parts:packed[b['name']]=primitive(b)
 for b in parts:
  n=b['name']
  if n.endswith('_back') and n.startswith('globe_'):continue
  pr=[packed[n]]
  if n.startswith('globe_') and n.endswith('_front'):pr.append(packed[n.replace('_front','_back')]);n=n.replace('_front','')
  i=w.node(n,pr)
  if any('targets'in p for p in pr):morphNodes.append(i)
 for old in oldA.j['animations']:
  c=next(q for q in old['channels']if q['target']['node']==64);s=old['samplers'][c['sampler']];t=w.put(oldA.arr(s['input']).ravel(),'SCALAR');v=w.put(oldA.arr(s['output']).ravel(),'SCALAR')
  w.j['animations'].append({'name':old['name'],'samplers':[{'input':t,'output':v,'interpolation':'LINEAR'}],'channels':[{'sampler':0,'target':{'node':i,'path':'weights'}} for i in morphNodes]})
 w.write(D/'B-modular-bare.glb');print('B actual GLB',sha(D/'B-modular-bare.glb'),'morph nodes',morphNodes,'mouth pigment changed texels',changed)
 (D/'B-pack-receipt.json').write_text(json.dumps({'BGLBSHA':sha(D/'B-modular-bare.glb'),'originalR3SHA':sha(SOURCE/'native-complete-head.glb'),'AClipTimingSourceSHA':sha(A),'mouthOnlyChangedSkinPixels':changed,'originalOpticalPNGByteExact':rawimage(source,1)==rawimage(GLB(D/'B-modular-bare.glb'),1),'morphNodes':morphNodes,'originalUnaffectedNodesGeometryRetained':['rear_cranium','neck','ear_R','ear_L','orbital_skin'],'clipNames':[a['name']for a in w.j['animations']]},indent=2)+'\n')
if __name__=='__main__':make_B()
