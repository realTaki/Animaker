"""Ordinary GLB of frozen candidate or native reference locks. Matte geometry-study material."""
import argparse,hashlib,json,struct,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def normal(P,F):
 n=np.zeros_like(P,dtype=float);t=P[F];v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 for j in range(3):np.add.at(n,F[:,j],v)
 d=np.linalg.norm(n,axis=1);ok=d>1e-20;n[ok]/=d[ok,None];n[~ok]=[0,1,0];return n.astype('<f4'),int((~ok).sum())
def edit(P,t,vec):
 q=np.clip((t-.75)/.25,0,1);return (P+(q*q*(3-2*q))[:,None]*vec).astype(np.float32).astype(float)
def build(locs,arm,out,obs,fitdir,truthdir=None):
 js={'asset':{'version':'2.0','generator':'Animake Q3/e9 actual original groom study'},'scene':0,'scenes':[{'nodes':[]}],'nodes':[],'meshes':[],'accessors':[],'bufferViews':[],'buffers':[{}],'materials':[{'name':'Neutral matte shape validation','doubleSided':arm=='B','pbrMetallicRoughness':{'baseColorFactor':[.72,.68,.61,1],'roughnessFactor':1,'metallicFactor':0}}]};blob=bytearray();expected={}
 def push(x,kind,comp,target):
  while len(blob)%4:blob.append(0)
  idx=len(js['bufferViews']);b=x.tobytes();js['bufferViews'].append({'buffer':0,'byteOffset':len(blob),'byteLength':len(b),'target':target});blob.extend(b)
  a={'bufferView':idx,'byteOffset':0,'componentType':comp,'count':len(x),'type':kind}
  if kind=='VEC3' and comp==5126:a['min']=x.min(0).tolist();a['max']=x.max(0).tolist()
  js['accessors'].append(a);return len(js['accessors'])-1
 for o in obs['locks']:
  id=o['id']
  if arm=='A':
   assert truthdir is not None;a=np.load(truthdir/f'{id}-native.npz');p=a['P'];e=edit(p,a['t'],np.asarray(o['edit_vector']));f=a['F'];uv=a['UV']
  else:
   a=np.load(fitdir/f'{id}-{arm}.npz');p=a['rest'];e=a['edited'];f=a['F'];uv=a['UV']
  for phase,P in [('rest',p),('edit',e)]:
   name=id+'-'+phase;P=np.asarray(P,dtype='<f4');I=np.asarray(f.ravel(),dtype='<u2');U=np.asarray(uv,dtype='<f4');N,zero=normal(P,np.asarray(f,int))
   attr={'POSITION':push(P,'VEC3',5126,34962),'NORMAL':push(N,'VEC3',5126,34962),'TEXCOORD_0':push(U,'VEC2',5126,34962)};ix=push(I,'SCALAR',5123,34963)
   js['meshes'].append({'name':name,'primitives':[{'attributes':attr,'indices':ix,'material':0}]});js['nodes'].append({'name':name,'mesh':len(js['meshes'])-1});js['scenes'][0]['nodes'].append(len(js['nodes'])-1)
   expected[name]={'V':len(P),'T':len(I)//3,'P_sha256':hashlib.sha256(P.tobytes()).hexdigest(),'I_sha256':hashlib.sha256(I.tobytes()).hexdigest(),'UV_sha256':hashlib.sha256(U.tobytes()).hexdigest(),'zero_normals_replaced':zero}
 while len(blob)%4:blob.append(0)
 js['buffers'][0]['byteLength']=len(blob);j=json.dumps(js,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
 b=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(blob))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(blob),0x004e4942)+blob
 path=out/f'{arm}-actual.glb';path.write_bytes(b)
 return {'arm':arm,'glb':path.name,'sha256':sha(path),'bytes':len(b),'nodes':expected}
def main():
 p=argparse.ArgumentParser();p.add_argument('--observations',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--truth',type=Path);a=p.parse_args()
 obs=json.loads(a.observations.read_text());a.out.mkdir(parents=True,exist_ok=True);fr=json.loads((a.fit/'freeze.json').read_text());assert fr['observations_sha256']==sha(a.observations)
 for r in fr['rows']:assert sha(a.fit/f'{r["id"]}-{r["arm"]}.npz')==r['npz_sha256']
 arms=['A'] if a.truth is not None else ['B','C'];o={'fit_freeze_sha256':sha(a.fit/'freeze.json'),'observations_sha256':sha(a.observations),'source':sha(Path(__file__)),'exports':[build(None,arm,a.out,obs,a.fit,a.truth)for arm in arms]}
 rec=a.out/('native-reference-receipt.json'if a.truth else 'candidate-export-freeze.json');rec.write_text(json.dumps(o,indent=2)+'\n');print('Actual GLB exports',[(x['arm'],x['sha256'])for x in o['exports']],sha(rec))
if __name__=='__main__':main()
