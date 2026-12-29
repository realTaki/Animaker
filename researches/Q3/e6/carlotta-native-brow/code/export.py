from pathlib import Path
import numpy as np,json,hashlib,struct
D=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=np.load(D/'private-native.npz');s=np.load(D/'private-patch-selection.npz');P=source['p19_1'];F=source['f19_1'];U=s['vertices'];b=s['boundary_ids'];fr=s['free_ids']
receipts={}
for k in 'AB':
 p=D/f'candidate-private/{k}-patch.npz';r=json.load(open(D/f'{k}-fit-receipt.json'));assert sha(p)==r['candidate_sha256']
 q=np.load(p);assert np.array_equal(q['faces'],s['patch_local_faces']);assert np.array_equal(q['points'][np.searchsorted(U,b)],P[b])
 V=P.copy();V[fr]=q['points'][np.searchsorted(U,fr)];assert np.array_equal(V[np.setdiff1d(np.arange(len(V)),fr)],P[np.setdiff1d(np.arange(len(V)),fr)])
 np.savez_compressed(D/f'candidate-private/{k}-native.npz',points=V,faces=F)
 buf=bytearray();views=[];acc=[]
 def add(x,t,ct,target):
  x=np.ascontiguousarray(x);buf.extend(b'\0'*(-len(buf)%4));j=len(views);views.append({'buffer':0,'byteOffset':len(buf),'byteLength':x.nbytes,'target':target});buf.extend(x.tobytes());i=len(acc);acc.append({'bufferView':j,'componentType':ct,'count':len(x),'type':t});return i
 v=V.astype('<f4');i=add(v,'VEC3',5126,34962);acc[i].update({'min':v.min(0).tolist(),'max':v.max(0).tolist()});N=np.zeros_like(V);n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
 for c in range(3):np.add.at(N,F[:,c],n)
 N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30);j=add(N.astype('<f4'),'VEC3',5126,34962);ix=add(F.astype('<u4').ravel(),'SCALAR',5125,34963)
 doc={'asset':{'version':'2.0','generator':'Animake private opaque fringe local patch study'},'buffers':[{'byteLength':len(buf)}],'bufferViews':views,'accessors':acc,'meshes':[{'primitives':[{'attributes':{'POSITION':i,'NORMAL':j},'indices':ix,'material':0}]}],'materials':[{'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[.52,.48,.45,1],'metallicFactor':0,'roughnessFactor':.8}}],'nodes':[{'name':k+'_h1','mesh':0}],'scenes':[{'nodes':[0]}],'scene':0}
 js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);buf.extend(b'\0'*(-len(buf)%4));dp=D/f'candidate-private/{k}-native.glb';dp.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
 receipts[k]={'native_sha256':sha(dp),'patch_sha256':sha(p),'V':len(V),'T':len(F),'local_patch_T':len(q['faces']),'outside_unchanged':True,'boundary_unchanged':True}
(D/'export-receipt.json').write_text(json.dumps(receipts,indent=2))
