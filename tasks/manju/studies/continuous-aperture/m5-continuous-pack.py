"""Actual fresh M5 continuous carrier vs actual M1 head. Standard GLB with
two physical triangle meshes and exact old selected/new patch edge lines.
No optics or rig assembly, diagnostic only."""
from pathlib import Path
import struct,json,hashlib
import numpy as np
D=Path(__file__).resolve().parent;raw=json.loads((D/'cage-inspect.json').read_text());a=np.load(D/'macro-fit.npz');b=np.load(D/'m5-carrier.npz')
I=np.array(raw['headF'],np.uint32);P=a['high'].astype('float32');Q=b['P'].astype('float32');F=b['F'].astype('uint32');selected=I;patch=F
def norm(p,i):
 p=p.astype(float);t=p[i];v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.zeros_like(p)
 for j in range(3):np.add.at(n,i[:,j],v)
 l=np.linalg.norm(n,axis=1);n[l>1e-12]/=l[l>1e-12,None];n[l<=1e-12]=[0,1,0];return n.astype('float32')
def ed(i):return np.asarray(sorted(set(tuple(sorted((int(x),int(y))))for f in i for x,y in zip(f,np.roll(f,-1)))),np.uint32)
buf=bytearray();acc=[];views=[];mesh=[];nodes=[]
def put(x,typ,ct,target):
 x=np.asarray(x);offset=len(buf);buf.extend(x.tobytes());views.append({'buffer':0,'byteOffset':offset,'byteLength':x.nbytes,'target':target});n={'SCALAR':1,'VEC3':3}[typ];q=x.reshape(-1,n);acc.append({'bufferView':len(views)-1,'componentType':ct,'count':len(q),'type':typ,'min':q.min(0).tolist(),'max':q.max(0).tolist()});buf.extend(b'\0'*((-len(buf))%4));return len(acc)-1
for name,p,i in [('actual_M1_high_head',P,I),('fresh_M5_high_head',Q,F)]:
 pr={'attributes':{'POSITION':put(p,'VEC3',5126,34962),'NORMAL':put(norm(p,i),'VEC3',5126,34962)},'indices':put(i,'SCALAR',5125,34963),'mode':4};mesh.append({'name':name,'primitives':[pr]});nodes.append({'name':name,'mesh':len(mesh)-1})
for name,p,i in [('actual_M1_selected_patch',P,selected),('actual_M5_new_patch',Q,patch)]:
 pr={'attributes':{'POSITION':put(p,'VEC3',5126,34962)},'indices':put(ed(i),'SCALAR',5125,34963),'mode':1};mesh.append({'name':name,'primitives':[pr]});nodes.append({'name':name,'mesh':len(mesh)-1})
g={'asset':{'version':'2.0','generator':'Animake isolated Manju M5 fresh continuous shape diagnostic'},'scenes':[{'nodes':list(range(4))}],'scene':0,'nodes':nodes,'meshes':mesh,'accessors':acc,'bufferViews':views,'buffers':[{'byteLength':len(buf)}]}
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4);o=D/'m5-continuous.glb';o.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(buf),0x004e4942)+buf)
print(hashlib.sha256(o.read_bytes()).hexdigest())
