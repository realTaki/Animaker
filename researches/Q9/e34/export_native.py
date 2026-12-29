"""One sparse standard native GLB export, all old buffers/attributes/tracks exact."""
import json,struct,copy,hashlib,time,sys
import numpy as np
from constants import *
from dq_native import Wrist,held,PosedGLB
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class Appender:
 def __init__(self,g):self.doc=copy.deepcopy(g.doc);self.bin=bytearray(g.file.bin);self.orig=len(self.bin)
 def view(self,b):
  while len(self.bin)%4:self.bin.append(0)
  i=len(self.doc['bufferViews']);self.doc['bufferViews'].append({'buffer':0,'byteOffset':len(self.bin),'byteLength':len(b)});self.bin.extend(b);return i
 def dense(self,x,kind='SCALAR',bounds=False):
  a=np.ascontiguousarray(x,'<f4');q={'bufferView':self.view(a.tobytes()),'componentType':5126,'count':len(a),'type':kind}
  if bounds:q.update(min=a.reshape(len(a),-1).min(0).tolist(),max=a.reshape(len(a),-1).max(0).tolist())
  i=len(self.doc['accessors']);self.doc['accessors'].append(q);return i
 def sparse(self,ids,v,n,index_view):
  v=np.ascontiguousarray(v,'<f4');i=len(self.doc['accessors']);m=np.vstack([v,np.zeros((1,3),'f4')]);self.doc['accessors'].append({'componentType':5126,'count':n,'type':'VEC3','min':m.min(0).tolist(),'max':m.max(0).tolist(),'sparse':{'count':len(ids),'indices':{'bufferView':index_view,'componentType':5123},'values':{'bufferView':self.view(v.tobytes())}}});return i
 def write(self,path):
  doc=self.doc;doc['buffers'][0]['byteLength']=len(self.bin);j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*((-len(j))%4);self.bin.extend(b'\0'*((-len(self.bin))%4));path.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(self.bin))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(self.bin),0x004e4942)+self.bin)
def main():
 start=time.monotonic();assert sha(SOURCE)==SOURCE_SHA;g=PosedGLB(SOURCE);w=Wrist(g);a=Appender(g);doc=a.doc;mesh=doc['meshes'][w.jdoc['mesh']];pr=mesh['primitives'][0];assert not pr.get('targets')and len(mesh['primitives'])==1 and len(w.P)<65536
 idx=a.view(np.ascontiguousarray(w.ids,'<u2').tobytes());keys={c:g.clip_keys(c)for c in CLIPS};assert [len(t)for t in keys.values()]==[107,53];count=sum(map(len,keys.values()));target=[];names=[];raw={};ins={};maxcond=0.;maxerr=0.
 for c,ts in keys.items():
  off=len(target);targetP=[];targetN=[]
  for i,t in enumerate(ts):
   if time.monotonic()-start>300:raise SystemExit('STOP export cap')
   P,N,L=w.direct(c,float(t));cond=float(np.linalg.cond(L[:,:3,:3]).max());maxcond=max(maxcond,cond)
   if cond>1e5 or not np.isfinite(cond):raise ValueError('Singular source blended matrix')
   d=np.linalg.solve(L[:,:3,:3],(P-L[:,:3,3])[:,:,None])[:,:,0]-w.P[w.ids]
   u=np.linalg.solve(L[:,:3,:3],N[:,:,None])[:,:,0];u/=np.linalg.norm(u,axis=1,keepdims=True);dn=u-w.N[w.ids]
   reproduced=np.einsum('vab,vb->va',L[:,:3,:3],w.P[w.ids]+d.astype('f4').astype(float))+L[:,:3,3]
   maxerr=max(maxerr,float(np.linalg.norm(reproduced-P,axis=1).max())*1000)
   target.append({'POSITION':a.sparse(w.ids,d,len(w.P),idx),'NORMAL':a.sparse(w.ids,dn,len(w.P),idx)})
   names.append(f'DQS_{c}_{i:03d}');targetP.append(P);targetN.append(N)
  # Standard exact source times, separate one-hot source clip support for this specific candidate.
  weights=np.zeros((len(ts),count),'f4');weights[np.arange(len(ts)),off+np.arange(len(ts))]=1.
  anim=next(x for x in doc['animations']if x['name']==c);si=len(anim['samplers']);anim['samplers'].append({'input':a.dense(ts,bounds=True),'output':a.dense(weights.ravel()),'interpolation':'LINEAR'});anim['channels'].append({'sampler':si,'target':{'node':w.node,'path':'weights'}})
  raw[c+'_P']=np.array(targetP);raw[c+'_N']=np.array(targetN);raw[c+'_t']=ts
  ins[c]={'original_keys':len(ts),'new_channel':1}
 mesh['weights']=[0.]*count;mesh.setdefault('extras',{})['targetNames']=names;pr['targets']=target
 np.savez_compressed(D/'private-analytic-target-keys.npz',ids=w.ids,**raw)
 path=D/'private-B.glb';a.write(path);b=PosedGLB(path);orig=g.doc;z=b.doc
 assert bytes(b.file.bin[:len(g.file.bin)])==bytes(g.file.bin)
 for k,v in orig.items():
  if k not in ('meshes','animations','buffers','accessors','bufferViews'):assert z[k]==v,k
 for k in ('accessors','bufferViews'):assert z[k][:len(orig[k])]==orig[k]
 for i,(x,y)in enumerate(zip(orig['meshes'],z['meshes'])):
  if x==y:continue
  assert i==w.jdoc['mesh'];v=copy.deepcopy(y);v.pop('weights');v['extras'].pop('targetNames')
  if not v['extras']:v.pop('extras')
  v['primitives'][0].pop('targets');assert v==x
 for x,y in zip(orig['animations'],z['animations']):
  if x!=y:assert x['name']in CLIPS and y['channels'][:len(x['channels'])]==x['channels']and y['samplers'][:len(x['samplers'])]==x['samplers']and len(y['channels'])==len(x['channels'])+1
 report={'source_sha256':SOURCE_SHA,'B_sha256':sha(path),'all_original_BINARY_prefix_accessors_views_exact':True,'all_original_source_P_N_I_UV_COLOR_W_J_native_node_skin_material_and_clip_channels_exact':True,'actual_eligible_sparse_raw_rows':len(w.ids),'sparse_target_count':len(target),'source_clip_keys':ins,'original_bytes':SOURCE.stat().st_size,'B_bytes':path.stat().st_size,'max_native_inverse_condition':maxcond,'max_encoded_key_mm':maxerr,'exact_fixed_held_roster':held(g),'elapsed_s':time.monotonic()-start}
 (D/'export-receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
