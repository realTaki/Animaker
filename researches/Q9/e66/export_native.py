"""One fixed candidate each; exact original GLB prefix, same 38 mapped native tracks, B only one existing helper."""
from qualify import *
from copy import deepcopy
import struct
NAME='e66_mapped_guard'
def write(path,doc,data):
 doc['buffers'][0]['byteLength']=len(data)
 js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4);data+=b'\0'*((-len(data))%4)
 path.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(data))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(data),b'BIN\0')+data)
def add(doc,b,arr,ty):
 arr=np.ascontiguousarray(arr,'<f4');b+=b'\0'*((-len(b))%4);i=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':len(b),'byteLength':arr.nbytes});b+=arr.tobytes()
 a={'bufferView':i,'componentType':5126,'count':len(arr),'type':ty}
 if ty=='SCALAR':a.update(min=[float(arr.min())],max=[float(arr.max())])
 k=len(doc['accessors']);doc['accessors'].append(a);return k
def continuous(a):
 a=np.asarray(a,float).copy()
 for i in range(1,len(a)):
   if a[i]@a[i-1]<0:a[i]*=-1
 return a
def main():
 s=Source();r=s.g.doc;doc=deepcopy(r);b=bytearray(s.g.file.bin);start=len(b)
 c=s.m.clip(CLIP);clip={'name':NAME,'samplers':[],'channels':[]}
 # Native original per-track timing, no resampling of 38 common channels.
 for name,tr in s.tracks.items():
    sm=c['samplers'][tr['sampler']];ts=s.m.array(sm['input']).ravel();orig=s.m.array(sm['output'])
    assert sm.get('interpolation','LINEAR')=='LINEAR' and np.all(np.diff(ts)>0)
    i=s.name[name];j=s.mn[name]
    vals=continuous((q(s.g.nodes[i])*q(s.m.nodes[j]).inv()*Rotation.from_quat(orig)).as_quat())
    x=add(doc,b,ts,'SCALAR');y=add(doc,b,vals,'VEC4');n=len(clip['samplers']);clip['samplers'].append({'input':x,'output':y,'interpolation':'LINEAR'});clip['channels'].append({'sampler':n,'target':{'node':i,'path':'rotation'}})
 doc['animations'].append(clip);write(D/'private-A.glb',deepcopy(doc),bytes(b))
 # Hand_R exact source keys; same native phase, existing leaf only.
 tr=s.tracks['Hand_R'];sm=c['samplers'][tr['sampler']];ts=s.m.array(sm['input']).ravel();aa=[];mincond=1.
 for t in ts:
   an,cond=s.twist(s.moves(t));mincond=min(cond,mincond)
   aa.append((Rotation.from_rotvec(s.localaxis*(.5*an))*q(s.g.nodes[s.h])).as_quat())
 assert mincond>.2 and np.max(np.abs(np.diff(np.unwrap(np.asarray([s.twist(s.moves(t))[0]for t in ts])))))<np.pi
 x=add(doc,b,ts,'SCALAR');y=add(doc,b,continuous(aa),'VEC4');n=len(clip['samplers']);clip['samplers'].append({'input':x,'output':y,'interpolation':'LINEAR'});clip['channels'].append({'sampler':n,'target':{'node':s.h,'path':'rotation'}})
 write(D/'private-B.glb',doc,bytes(b))
 out={'source_sha256':SHA(SRC),'motion_sha256':SHA(MOT),'common_mapped_tracks':38,'helper_tracks_B_only':1,'helper_source_hand_keys':len(ts),'helper_swing_twist_condition_min_at_source_keys':mincond,'original_binary_prefix_bytes':start,'candidate_sha256':{a:SHA(D/f'private-{a}.glb')for a in 'AB'},'source_full_original_clips':[(a['name'],len(a['channels']))for a in r['animations']]}
 (D/'export-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
