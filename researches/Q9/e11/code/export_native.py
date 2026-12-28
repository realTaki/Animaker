"""Candidate-only ordinary editable GLB with generic semantic rig and same frozen poses.
No VRoid mesh or native skin table is opened; only known joint landmarks and mapped transforms.
"""
import argparse,struct,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from common import C,sha,dump,ROOT,vnorm
def components(P,F):
 parent=list(range(len(P)))
 def root(i):
  while parent[i]!=i:
   parent[i]=parent[parent[i]];i=parent[i]
  return i
 for a,b,c in F:parent[root(a)]=root(b);parent[root(c)]=root(b)
 L=np.array([root(i)for i in range(len(P))]);return [F[L[F[:,0]]==k]for k in sorted(set(L),key=lambda k:np.flatnonzero(L==k)[0])]
class Pack:
 def __init__(self):
  self.bin=bytearray();self.j={'asset':{'version':'2.0','generator':'Original Animake semantic body junction study'},'scene':0,'scenes':[{'nodes':[]}],'nodes':[],'meshes':[],'materials':[{'name':'Original neutral clay','pbrMetallicRoughness':{'baseColorFactor':[.75,.71,.66,1.],'metallicFactor':0,'roughnessFactor':.92},'doubleSided':False}],'accessors':[],'bufferViews':[],'skins':[],'animations':[],'buffers':[]}
 def arr(self,x,ty,target=None,extents=False):
  X=np.ascontiguousarray(x);d=np.dtype(X.dtype);ctype={np.dtype('<f4'):5126,np.dtype('<u2'):5123,np.dtype('<u4'):5125}[d]
  self.bin.extend(bytes((-len(self.bin))%4));off=len(self.bin);raw=X.tobytes();self.bin.extend(raw);v={'buffer':0,'byteOffset':off,'byteLength':len(raw)}
  if target:v['target']=target
  a={'bufferView':len(self.j['bufferViews']),'componentType':ctype,'count':len(X),'type':ty}
  if extents:
   a.update(min=np.min(X,axis=0).reshape(-1).tolist(),max=np.max(X,axis=0).reshape(-1).tolist())
  self.j['bufferViews'].append(v);self.j['accessors'].append(a);return len(self.j['accessors'])-1
 def node(self,n):self.j['nodes'].append(n);return len(self.j['nodes'])-1
 def save(self,file):
  self.bin.extend(bytes((-len(self.bin))%4));self.j['buffers']=[{'byteLength':len(self.bin)}];txt=json.dumps(self.j,separators=(',',':')).encode();txt+=b' '*((-len(txt))%4)
  file.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(txt)+len(self.bin))+struct.pack('<I4s',len(txt),b'JSON')+txt+struct.pack('<I4s',len(self.bin),b'BIN\0')+self.bin)
def export(path,arm,model,rt):
 X=np.load(model);P,F,J,W=[X[k]for k in ['P','F','J','W']];names=C['candidate_rig_names'];anchors={k:np.array(v,float)for k,v in rt['anchors'].items()};par=rt['parents']
 pack=Pack();rest=[]
 for k in names:
  m=np.eye(4);m[:3,3]=anchors[k]/1000;rest.append(m)
 rest=np.stack(rest);idx={k:i for i,k in enumerate(names)}
 for k in names:
  T=rest[idx[k],:3,3]-(rest[idx[par[k]],:3,3]if par[k]else 0)
  pack.node({'name':k+'-joint','translation':T.tolist()})
 for k in names:
  if par[k]:pack.j['nodes'][idx[par[k]]].setdefault('children',[]).append(idx[k])
 pack.j['scenes'][0]['nodes']=[idx['hips']]
 inverse=np.linalg.inv(rest).transpose((0,2,1)).reshape(-1,16).astype('<f4')
 pack.j['skins']=[{'name':'Original fixture semantic skeleton','joints':list(range(len(names))),'skeleton':idx['hips'],'inverseBindMatrices':pack.arr(inverse,'MAT4')}]
 mappings=[]
 for j,f in enumerate(components(P,F)):
  used=np.unique(f);remap=np.full(len(P),-1);remap[used]=np.arange(len(used));ff=remap[f].astype('<u2');p=P[used].astype(float)*.001
  normals=vnorm(p,ff).astype('<f4');uv=np.c_[p[:,0]/1.6+.5,p[:,1]/1.6+.5].astype('<f4');attrs={'POSITION':pack.arr(p.astype('<f4'),'VEC3',34962,True),'NORMAL':pack.arr(normals,'VEC3',34962),'TEXCOORD_0':pack.arr(uv,'VEC2',34962),'JOINTS_0':pack.arr(J[used].astype('<u2'),'VEC4',34962),'WEIGHTS_0':pack.arr(W[used].astype('<f4'),'VEC4',34962)}
  label='connected body'if arm=='B'else f'disjoint-body-part-{j}'
  prim={'attributes':attrs,'indices':pack.arr(ff.ravel(),'SCALAR',34963),'mode':4,'material':0}
  pack.j['meshes'].append({'name':label,'primitives':[prim]});ni=pack.node({'name':label,'mesh':len(pack.j['meshes'])-1,'skin':0});pack.j['scenes'][0]['nodes'].append(ni);mappings.append({'name':label,'global_ids':used.tolist()})
 # Actual mapped target world matrices in centered mm. Produce generic candidate rest skeleton
 # and quaternion native animation channels in exactly same metric pose, not original donor bones.
 scale=np.diag([.001,.001,.001,1.]);sc_inv=np.linalg.inv(scale);maxtranslation=0.
 for action,keys in C['motion_keys'].items():
  poses=[p for p in rt['poses']if p['action']==action];assert [p['key']for p in poses]==keys
  tt=np.array([p['time']for p in poses],dtype='<f4');ta=pack.arr(tt,'SCALAR',extents=True);local=[]
  for p in poses:
   M=scale@np.array(p['candidate_skin_transforms'])@sc_inv;G=M@rest;D=[]
   for k in names:
    i=idx[k];q=np.linalg.inv(G[idx[par[k]]])@G[i]if par[k] else G[i]
    localT=np.asarray(pack.j['nodes'][i]['translation']);maxtranslation=max(maxtranslation,float(np.max(np.abs(q[:3,3]-localT))))
    assert np.max(np.abs(q[:3,:3].T@q[:3,:3]-np.eye(3)))<1e-8 and np.linalg.det(q[:3,:3])>0
    D.append(Rotation.from_matrix(q[:3,:3]).as_quat())
   local.append(D)
  local=np.stack(local);sam=[];ch=[]
  for i,k in enumerate(names):
   q=local[:,i].copy()
   for j in range(1,len(q)):
    if q[j]@q[j-1]<0:q[j]*=-1
   u=pack.arr(q.astype('<f4'),'VEC4');sam.append({'input':ta,'output':u,'interpolation':'LINEAR'});ch.append({'sampler':i,'target':{'node':i,'path':'rotation'}})
  pack.j['animations'].append({'name':action+'-held-key-samples','samplers':sam,'channels':ch})
 assert maxtranslation<=1e-8,(arm,maxtranslation)
 pack.save(path)
 return {'candidate_sha256':sha(path),'global_vertex_count':len(P),'primitive_count':len(mappings),'mappings':mappings,'max_fixed_rest_local_translation_error_m':maxtranslation,'native_clip_names':[x['name']for x in pack.j['animations']]}
def main():
 p=argparse.ArgumentParser();p.add_argument('--fit',type=Path,required=True);p.add_argument('--retarget',type=Path,required=True);p.add_argument('--export',type=Path,required=True);a=p.parse_args()
 assert not a.export.exists();freeze=json.loads((a.fit/'rest-freeze.json').read_text());assert freeze['prereg_code_sha256']==sha(ROOT/'code.sha256')
 for n,h in freeze['files'].items():assert sha(a.fit/n)==h
 a.export.mkdir();rt=json.loads(a.retarget.read_text());r={}
 for k in 'AB':
  r[k]=export(a.export/f'{k}.glb',k,a.fit/f'{k}-original.npz',rt)
 dump(a.export/'map-private.json',r)
 files={p.name:sha(p)for p in a.export.iterdir() if p.is_file()};dump(a.export/'native-freeze.json',{'rest_freeze_sha256':sha(a.fit/'rest-freeze.json'),'retarget_private_sha256':sha(a.retarget),'files':files,'prereg_code_sha256':sha(ROOT/'code.sha256')})
 print('both native candidate GLB frozen',sha(a.export/'native-freeze.json'),[(k,r[k]['candidate_sha256'])for k in r],flush=True)
if __name__=='__main__':main()
