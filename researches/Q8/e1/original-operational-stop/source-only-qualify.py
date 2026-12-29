"""Source-only metadata/support census of the already-authorized Willow R49.
No source render, no held trajectory values emitted, no fitted controls/geometry."""
import argparse,collections,hashlib,json,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
data=a.source.read_bytes();sha=hashlib.sha256(data).hexdigest();assert sha=='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
length,kind=struct.unpack_from('<II',data,12);doc=json.loads(data[20:20+length]);n2,k2=struct.unpack_from('<II',data,20+length);buf=memoryview(data)[28+length:28+length+n2]
assert kind==0x4e4f534a and k2==0x004e4942
def scalar(i):
 ac=doc['accessors'][i];assert ac['componentType']==5126 and ac['type']=='SCALAR' and 'sparse' not in ac
 v=doc['bufferViews'][ac['bufferView']];assert v.get('byteStride',4)==4
 return struct.unpack_from('<'+'f'*ac['count'],buf,v.get('byteOffset',0)+ac.get('byteOffset',0))
pure={'Joyful smile':'Joy','Natural blink':'Blink','Closed-lip smile':'ClosedSmile','Calm gaze':'CalmGaze'}
held={'Eyes closed smile':{'Blink','Joy'},'Closed-lip eye smile':{'Blink','ClosedSmile'},'Calm closed-lip smile':{'CalmGaze','ClosedSmile'}}
unsupported={'Upward gaze':{'GazeUp'}}
owners={}
for i,n in enumerate(doc['nodes']):
 if 'mesh' not in n:continue
 names=doc['meshes'][n['mesh']].get('extras',{}).get('targetNames',[])
 if names:owners[i]=(n['name'],names)
all_names=collections.Counter(x for _,k in owners.values()for x in k)
roster={}
for anim in doc['animations']:
 name=anim['name']
 if name not in pure and name not in held and name not in unsupported:continue
 assert all(ch['target']['path']=='weights'for ch in anim['channels'])
 tracks=collections.defaultdict(list);key_counts=set();durations=set()
 for ch in anim['channels']:
  node=ch['target']['node'];_,names=owners[node];sam=anim['samplers'][ch['sampler']]
  assert sam.get('interpolation','LINEAR')=='LINEAR';t=scalar(sam['input']);w=scalar(sam['output']);assert len(w)==len(t)*len(names)
  key_counts.add(len(t));durations.add(max(t))
  for j,label in enumerate(names):
   seq=tuple(w[i*len(names)+j] for i in range(len(t)))
   if any(abs(x)>1e-7 for x in seq):tracks[label].append((t,seq))
 expected={pure[name]}if name in pure else held.get(name,unsupported.get(name))
 assert set(tracks)==expected
 assert all(len(v)==all_names[k] and all(x==v[0] for x in v) for k,v in tracks.items())
 row=dict(clip=name,designation='pure development' if name in pure else 'future authored mixture holdout' if name in held else 'out of domain, separately excluded',active_semantic_names=sorted(tracks),linked_owner_counts={k:len(v)for k,v in tracks.items()},native_channels=len(anim['channels']),all_active_same_name_native_tracks_exact=True,native_interpolation='LINEAR',duration_s=sorted(durations),native_key_count=sorted(key_counts))
 if name in pure:
  t,w=tracks[pure[name]][0]
  row['pure_development_only_numeric_key_levels']=sorted(set(w))
  row['pure_development_only_native_key_times']=t
  assert set(w)=={0.,1.}
 # For held/unsupported paths, retain only support names and schema, never target sampled values or images.
 roster[name]=row
assert set(roster)==set(pure)|set(held)|set(unsupported)
assert set().union(*held.values())<=set(pure.values())
groups={'mouth_rim':[323],'mouth_cavity':[324],'upper_teeth':[325],'mandibular_ink':[326],
 'eye_plus_white':[333],'eye_plus_iris':[334,335,336,337,338],'eye_plus_lid':[339,340],'eye_plus_brow':[341],
 'eye_minus_white':[342],'eye_minus_iris':[343,344,345,346,347],'eye_minus_lid':[348,349],'eye_minus_brow':[350]}
assert all(i in owners for v in groups.values()for i in v)
r=dict(scope='Source-only native schema/support census, exact already user-owned Willow R49; no new data acquisition/fit/training/test pose, no native source output.',source_sha256=sha,source_bytes=len(data),actual_weight_only_clips=8,actual_mesh_name_linked_controls=dict(all_names),groups={k:[{'native_node':i,'name':owners[i][0]}for i in v]for k,v in groups.items()},source_head_owner={'native_node':322,'name':owners[322][0]},clips=roster,qualification='Same-name owner tracks identical; all held mixture active names supported by four pure development clips. Upward gaze has unique GazeUp and is out of domain. Prospective visibility/measurement rank, independent held acquisition and actual proof still pending.',no_held_numeric_controls_or_renders_emitted=True,original_source_unchanged=True)
with a.out.open('x')as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
print(sha,len(roster),'native clips; linked controls',dict(all_names),'pure four / held three / out of domain one; no source render or training')
