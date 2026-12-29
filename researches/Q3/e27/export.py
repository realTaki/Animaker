"""Portable private standard native GLB diagnostic of actual fitted rings."""
import json,struct,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def export(k):
 a=np.load(D/f'{k}-geometry-private.npz');P=a['P'];F=a['F'];cr=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);n=np.zeros_like(P)
 for i in range(3):np.add.at(n,F[:,i],cr)
 n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
 p=P.astype('<f4');f=F.astype('<u4');n=n.astype('<f4');uv=a['UV'].astype('<f4');buf=bytearray();views=[];acc=[]
 def add(x,t,ct,tar):
  x=np.ascontiguousarray(x);buf.extend(b'\0'*((-len(buf))%4));i=len(views);views.append({'buffer':0,'byteOffset':len(buf),'byteLength':x.nbytes,'target':tar});buf.extend(x.tobytes());j=len(acc);acc.append({'bufferView':i,'componentType':ct,'count':len(x),'type':t});return j
 ip=add(p,'VEC3',5126,34962);acc[ip].update({'min':p.min(0).tolist(),'max':p.max(0).tolist()});nn=add(n,'VEC3',5126,34962);u=add(uv,'VEC2',5126,34962);ix=add(f.ravel(),'SCALAR',5125,34963)
 doc={'asset':{'version':'2.0','generator':'Animake private observed section support study'},'buffers':[{'byteLength':len(buf)}],'bufferViews':views,'accessors':acc,'meshes':[{'primitives':[{'attributes':{'POSITION':ip,'NORMAL':nn,'TEXCOORD_0':u},'indices':ix,'material':0}]}],'materials':[{'pbrMetallicRoughness':{'baseColorFactor':[.63,.63,.63,1],'roughnessFactor':.78,'metallicFactor':0}}],'nodes':[{'mesh':0,'name':k+' actual observed section model'}],'scenes':[{'nodes':[0]}],'scene':0}
 js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4));q=D/(k+'.glb');q.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
 return {'native_sha':sha(q),'T':len(F),'V':len(P)}
if __name__=='__main__':(D/'export-receipt-private.json').write_text(json.dumps({k:export(k)for k in 'AB'},indent=2)+'\n')
