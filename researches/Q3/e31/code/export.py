"""Private diagnostic standard GLB geometry export/readback, no source material or rig assets."""
from pathlib import Path
import numpy as np,json,hashlib,struct,sys
D=Path(__file__).resolve().parent;sys.path.insert(0,__import__('os').environ['ANIMAKE_QA']);from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();out={};T=D/'native-export-private';T.mkdir(exist_ok=True)
for k in [9,13]:
 c=np.asarray(json.load(open(D/f'observed/id{k}/packet.json'))['camera'][0]['target_m']);i=np.load(D/f'candidate-private/id{k}-initial.npz')
 for arm in ['initial','A','B']:
  st=i if arm=='initial'else np.load(D/f'candidate-private/id{k}-{arm}-states.npz');p=c+(st['P0']if arm=='initial'else st['selected_states'][-1])/1000;f=st['F'];assert p.shape==(130,3)and f.shape==(256,3);buff=bytearray();views=[];acc=[]
  def add(x,t,ct,target):
   x=np.ascontiguousarray(x);buff.extend(b'\0'*(-len(buff)%4));v=len(views);views.append({'buffer':0,'byteOffset':len(buff),'byteLength':x.nbytes,'target':target});buff.extend(x.tobytes());j=len(acc);acc.append({'bufferView':v,'componentType':ct,'count':len(x),'type':t});return j
  P=p.astype('<f4');j=add(P,'VEC3',5126,34962);acc[j].update({'min':P.min(0).tolist(),'max':P.max(0).tolist()});N=np.zeros_like(p);n=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
  for t in range(3):np.add.at(N,f[:,t],n)
  N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30);ii=add(N.astype('<f4'),'VEC3',5126,34962);ix=add(f.astype('<u2').ravel(),'SCALAR',5123,34963)
  doc={'asset':{'version':'2.0','generator':'Animake private geometry-only iterative lock test'},'buffers':[{'byteLength':len(buff)}],'bufferViews':views,'accessors':acc,'meshes':[{'primitives':[{'attributes':{'POSITION':j,'NORMAL':ii},'indices':ix,'material':0}]}],'materials':[{'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[.51,.47,.43,1],'metallicFactor':0,'roughnessFactor':.7}}],'nodes':[{'name':f'id{k}-{arm}','mesh':0}],'scenes':[{'nodes':[0]}],'scene':0}
  js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);buff.extend(b'\0'*(-len(buff)%4));o=T/f'id{k}-{arm}.glb';o.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(buff))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buff),b'BIN\0')+buff)
  read=PosedGLB(o).parts();assert len(read)==1 and np.array_equal(read[0].points,P.astype(float))and np.array_equal(read[0].triangles,f);out[f'{k}/{arm}']={'native_GLB_sha256':sha(o),'T':len(f),'V':len(P),'independent_P_I_exact':True}
(D/'export-receipt.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
