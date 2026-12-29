"""Actual A/B mirror predictions. All arithmetic consumes sanitized neutral+Left source only."""
from pathlib import Path
import sys,json,hashlib,struct,time,copy
import numpy as np
from scipy.spatial.transform import Rotation as R
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
SOURCE=C/'dist/pilot/anime-pilot-quad.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(SOURCE)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
z=np.load(D/'private-input-neutral-left.npz');assert set(z.files)=={'times','nodeids','pair_index','neutral','left','static_rest_reflect_parent','neutral_pose_reflect_parent'}
times=z['times'];nodeids=z['nodeids'];pair=z['pair_index'];q0=z['neutral'];ql=z['left'];S=len(times);assert q0.shape==ql.shape==(121,8,4)
Q0=R.from_quat(q0.reshape(-1,4)).as_matrix().reshape(S,8,3,3);QL=R.from_quat(ql.reshape(-1,4)).as_matrix().reshape(S,8,3,3)
delta=QL[:,pair]@np.swapaxes(Q0[:,pair],-1,-2)
raw=SOURCE.read_bytes();jlen=struct.unpack_from('<I',raw,12)[0];original=json.loads(raw[20:20+jlen]);oldbin=raw[28+jlen:];g=PosedGLB(SOURCE);assert len(oldbin)==len(g.file.bin)
# Only source neutral animation document/track metadata is read here. The full
# original BIN prefix and source animations are preserved opaque for custody.
base=next(a for a in original['animations']if a['name']=='Helm_Loop')
def write(a,Cmat):
 tic=time.monotonic();out=Cmat@delta@np.swapaxes(Cmat,-1,-2)@Q0;assert abs(np.linalg.det(out)-1).max()<1e-6
 q=R.from_matrix(out.reshape(-1,3,3)).as_quat().reshape(121,8,4);q=np.where(np.sum(q*q0,axis=-1,keepdims=True)<0,-q,q).astype('<f4')
 doc=copy.deepcopy(original);buf=bytearray(oldbin);clip=copy.deepcopy(base);clip['name']='e60_controlled_reflect';changed=[]
 def append(x,old):
  ac=copy.deepcopy(doc['accessors'][old]);assert ac['componentType']==5126 and ac['type']=='VEC4'and ac['count']==len(x)==121
  buf.extend(b'\0'*(-len(buf)%4));off=len(buf);buf.extend(np.ascontiguousarray(x,'<f4').tobytes());vid=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':x.nbytes});ac['bufferView']=vid;ac.pop('byteOffset',None);ac.pop('sparse',None)
  if 'min'in ac:ac['min']=x.min(0).tolist()
  if 'max'in ac:ac['max']=x.max(0).tolist()
  new=len(doc['accessors']);doc['accessors'].append(ac);return new
 for ch in clip['channels']:
  tar=ch['target'];k=tar['node'];s=clip['samplers'][ch['sampler']]
  if tar['path']=='rotation'and k in nodeids:
   i=int(np.flatnonzero(nodeids==k)[0]);assert np.array_equal(g.array(s['input']).ravel().astype('<f4'),times)
   old=s['output'];s['output']=append(q[:,i],old);changed.append({'node_id':k,'native_sampler':ch['sampler'],'source_neutral_output_accessor':old,'new_mirror_output_accessor':s['output']})
 assert len(changed)==8
 doc['animations'].append(clip);doc['buffers'][0]['byteLength']=len(buf);same=copy.deepcopy(doc);same['animations'].pop();same['buffers'][0]['byteLength']=original['buffers'][0]['byteLength'];same['bufferViews']=same['bufferViews'][:len(original['bufferViews'])];same['accessors']=same['accessors'][:len(original['accessors'])];assert same==original
 j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4);buf+=b'\0'*(-len(buf)%4);p=D/f'private-{a}.glb';size=12+8+len(j)+8+len(buf);p.write_bytes(struct.pack('<4sII',b'glTF',2,size)+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
 o=PosedGLB(p);assert bytes(o.file.bin[:len(oldbin)])==oldbin and o.doc['animations'][:-1]==original['animations']
 for c in changed:
  i=int(np.flatnonzero(nodeids==c['node_id'])[0]);assert np.array_equal(o.array(c['new_mirror_output_accessor']).astype('<f4').view('u4'),q[:,i].view('u4'))
 return {'candidate_SHA256':sha(p),'original_BIN_prefix_exact':True,'original_document_unchanged_except_one_appended_native_clip_accessors_and_views':True,'new_clip_name':clip['name'],'all_source_clip_count':len(original['animations']),'new_clip_channels':len(clip['channels']),'new_clip_selected_channels':changed,'new_clip_other_channels_exact_neutral_refs':True,'all_source_key_times_exact':True,'source_key_count':121,'native_bytes':p.stat().st_size,'seconds':time.monotonic()-tic}
r={'scope':'A static actual bind parent mapping vs B actual native neutral time-varying parent mapping. Predictions consume only source private-input-neutral-left.npz; original source file copied with existing native clips unchanged; no Right target arrays/evaluation used.','source_observations_SHA256':sha(D/'private-input-neutral-left.npz'),'source_SHA256':sha(SOURCE),'arms':{}}
for a,c in [('A',z['static_rest_reflect_parent'][None]),('B',z['neutral_pose_reflect_parent'])]:r['arms'][a]=write(a,c)
(D/'build-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
