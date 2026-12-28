"""Standard fixed portable head-only M5 diagnostic. Actual aperture skin and
shallow optic triangles. Local anatomical intrinsic RGB iris texture, no source
image pixels, no camera-conditioned deformation or rig."""
from pathlib import Path
import struct,json,hashlib,io
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;d=np.load(D/'m5-aperture.npz');P=d['P'].astype('float32');F=[d[k].astype('uint32')for k in ('S','E0','E1')]
# H-normalized design units for isolated diagnostic; a final role root scale
# is intentionally not assigned until author approves head architecture.
def norm(p,i):
 t=p[i].astype(float);v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.zeros_like(p,dtype=float)
 for j in range(3):np.add.at(n,i[:,j],v)
 l=np.linalg.norm(n,axis=1);n[l>1e-12]/=l[l>1e-12,None];n[l<=1e-12]=[0,1,0];return n.astype('float32')
# True physically shared geometric surface normals derived on the welded
# whole shell (rim skin-optic appears continuous in clay).
N=norm(P,np.vstack(F))
# Source palette manually selected; no reference image projected/baked.
size=512;y,x=np.indices((size,size));X=.075+.23*x/(size-1);Y=.425-.19*y/(size-1)
q=((X-.173)/.059)**2+((Y-.3306)/.078)**2
rgb=np.zeros((size,size,3),float);rgb[:]=[244,231,231]
def mix(target,w):
 global rgb
 w=np.clip(w,0,1)[...,None];rgb=rgb*(1-w)+np.asarray(target)*w
r=np.sqrt(q);iris=np.clip((1-r)/.018,0,1)
# Soft iris body with dark upper pigment, bright rose lower region.
tone=np.clip((.36-Y)/.10,0,1)
base=np.stack([151+65*tone,35+23*tone,73+31*tone],axis=-1)
mix(base,iris);mix([74,21,44],iris*np.clip((r-.88)/.10,0,1))
pupil=((X-.176)/.018)**2+((Y-.355)/.041)**2;mix([61,20,35],np.clip((1-np.sqrt(pupil))/.08,0,1)*iris)
g=((X-.181)/.023)**2+((Y-.289)/.018)**2;mix([246,135,162],np.clip((1-np.sqrt(g))/.22,0,1)*iris)
g=((X-.147)/.010)**2+((Y-.333)/.010)**2;mix([255,244,240],np.clip((1-np.sqrt(g))/.18,0,1)*iris)
# Narrow fixed upper lash pigment internal to actual aperture; placeholder
# deliberately not an external thick eyelid/wing mesh.
def bez(a,b,c,d):
 t=np.linspace(0,1,160);return np.c_[(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3]@np.array([a,b,c,d])
u=bez([.087,.342],[.145,.410],[.247,.414],[.290,.373])
upper=np.interp(X,u[:,0],u[:,1]);dist=upper-Y
w=(.006+.010*np.sin(np.clip((X-.087)/.203,0,1)*np.pi))*(X>=.087)*(X<=.29);mix([52,21,32],np.clip((w-dist)/.004,0,1)*(dist>=-.004))
png=io.BytesIO();Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(png,format='PNG');img=png.getvalue()
buf=bytearray();acc=[];views=[];mesh=[];nodes=[]
def put(x,typ,ct,target):
 offset=len(buf);buf.extend(x.tobytes());views.append({'buffer':0,'byteOffset':offset,'byteLength':x.nbytes,'target':target});n={'SCALAR':1,'VEC2':2,'VEC3':3}[typ];q=x.reshape(-1,n);acc.append({'bufferView':len(views)-1,'componentType':ct,'count':len(q),'type':typ,'min':q.min(0).tolist(),'max':q.max(0).tolist()});buf.extend(b'\0'*((-len(buf))%4));return len(acc)-1
for j,(name,i) in enumerate(zip(['manju_M5_skin','manju_M5_R_optical','manju_M5_L_optical'],F)):
 ix=np.unique(i);mp=np.full(len(P),-1,int);mp[ix]=np.arange(len(ix));p=P[ix];n=N[ix];i=mp[i].astype('uint32')
 at={'POSITION':put(p,'VEC3',5126,34962),'NORMAL':put(n,'VEC3',5126,34962)}
 if j:
  uv=np.c_[(abs(p[:,0])-.075)/.23,(.425-p[:,1])/.19].astype('float32');assert uv.min()>=0 and uv.max()<=1
  at['TEXCOORD_0']=put(uv,'VEC2',5126,34962)
 pr={'attributes':at,'indices':put(i,'SCALAR',5125,34963),'mode':4,'material':int(j>0)};mesh.append({'name':name,'primitives':[pr]});nodes.append({'name':name,'mesh':len(mesh)-1})
off=len(buf);buf.extend(img);views.append({'buffer':0,'byteOffset':off,'byteLength':len(img)});buf.extend(b'\0'*((-len(buf))%4))
g={'asset':{'version':'2.0','generator':'Animake Manju M5 immutable carrier / shallow physical aperture diagnostic; H-normalized units'},
'scenes':[{'nodes':list(range(3))}],'scene':0,'nodes':nodes,'meshes':mesh,'accessors':acc,'bufferViews':views,'buffers':[{'byteLength':len(buf)}],
'materials':[{'name':'intrinsic peach skin','pbrMetallicRoughness':{'baseColorFactor':[.89,.66,.57,1],'metallicFactor':0,'roughnessFactor':1}},{'name':'fixed local anatomical optics','pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':0,'roughnessFactor':.92}}],
'images':[{'bufferView':len(views)-1,'mimeType':'image/png'}],'textures':[{'source':0,'sampler':0}],'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}]}
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4);o=D/'m5-aperture.glb';o.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(buf),0x004e4942)+buf)
print(hashlib.sha256(o.read_bytes()).hexdigest())
