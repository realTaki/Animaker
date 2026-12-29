from pathlib import Path
import numpy as np,json,hashlib,struct
D=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();out={}
for k in 'AB':
 a=np.load(D/f'candidate-private/{k}.npz');p=a['P'];f=a['F'];assert p.shape==(122,3)and f.shape==(240,3);buff=bytearray();views=[];acc=[]
 def add(x,t,ct,target):
  x=np.ascontiguousarray(x);buff.extend(b'\0'*(-len(buff)%4));v=len(views);views.append({'buffer':0,'byteOffset':len(buff),'byteLength':x.nbytes,'target':target});buff.extend(x.tobytes());i=len(acc);acc.append({'bufferView':v,'componentType':ct,'count':len(x),'type':t});return i
 P=p.astype('<f4');i=add(P,'VEC3',5126,34962);acc[i].update({'min':P.min(0).tolist(),'max':P.max(0).tolist()});N=np.zeros_like(p);n=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
 for t in range(3):np.add.at(N,f[:,t],n)
 N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30);ii=add(N.astype('<f4'),'VEC3',5126,34962);ix=add(f.astype('<u2').ravel(),'SCALAR',5123,34963)
 d={'asset':{'version':'2.0','generator':'Animake private observed return-curve sweep'},'buffers':[{'byteLength':len(buff)}],'bufferViews':views,'accessors':acc,'meshes':[{'primitives':[{'attributes':{'POSITION':i,'NORMAL':ii},'indices':ix,'material':0}]}],'materials':[{'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[.52,.47,.43,1],'metallicFactor':0,'roughnessFactor':.7}}],'nodes':[{'name':k+'_return_curl','mesh':0}],'scenes':[{'nodes':[0]}],'scene':0}
 js=json.dumps(d,separators=(',',':')).encode();js+=b' '*(-len(js)%4);buff.extend(b'\0'*(-len(buff)%4));o=D/f'candidate-private/{k}.glb';o.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(buff))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buff),b'BIN\0')+buff);out[k]={'native_GLB_sha256':sha(o),'T':240,'V':122}
(D/'export-receipt.json').write_text(json.dumps(out,indent=2))
