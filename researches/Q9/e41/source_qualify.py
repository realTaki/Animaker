"""Read exact authorized original GLB chunks/ownership/bit-zero source target census. No candidate."""
import json,hashlib,struct,collections,sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
S={'Pilot':C/'dist/pilot/anime-pilot-quad.glb','Willow':C/'dist/willow/willow-wardrobe.glb'}
SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 b=p.read_bytes();assert struct.unpack_from('<4sII',b)==(b'glTF',2,len(b));n,k=struct.unpack_from('<II',b,12);assert k==0x4e4f534a
 j=json.loads(b[20:20+n]);q,k=struct.unpack_from('<II',b,20+n);assert k==0x004e4942 and 28+n+q==len(b);return j,b[28+n:28+n+q]
def view_refs(x,path=()):
 if isinstance(x,dict):
  for k,v in x.items():
   if k=='bufferView':yield tuple(path+(k,)),v
   else:yield from view_refs(v,path+(k,))
 elif isinstance(x,list):
  for k,v in enumerate(x):yield from view_refs(v,path+(k,))
def inspect(p):
 j,b=read(p);assert len(j['buffers'])==1 and 'uri'not in j['buffers'][0]
 refs=collections.defaultdict(list)
 for path,v in view_refs(j):refs[v].append(path)
 assert set(j.get('extensionsUsed',[]))<={'KHR_materials_unlit'} and not j.get('extensionsRequired')
 # Fail closed on unknown buffer references, any compressed view or skipped external buffer.
 for v,pp in refs.items():
  for path in pp:assert path[0]in ('accessors','images')and (len(path)==3 or (path[0]=='accessors' and path[2]=='sparse')),(v,path)
 V=j['bufferViews'];base_size=j['buffers'][0]['byteLength'];ranges=[]
 for i,v in enumerate(V):
  assert v.get('buffer',0)==0 and not v.get('extensions')and v.get('byteOffset',0)%4==0
  a=v.get('byteOffset',0);z=a+v['byteLength'];assert z<=len(b);ranges.append((a,z,i))
 ranges.sort();assert all(ranges[i][1]<=ranges[i+1][0]for i in range(len(ranges)-1));coverage=sum(z-a for a,z,i in ranges)
 targetmap=collections.defaultdict(list);other=set()
 for i,m in enumerate(j['meshes']):
  for k,p0 in enumerate(m['primitives']):
   other.update(p0['attributes'].values())
   if 'indices'in p0:other.add(p0['indices'])
   for q,t in enumerate(p0.get('targets',[])):
    assert all(z in ('POSITION','NORMAL','TANGENT')for z in t)
    for name,a in t.items():targetmap[a].append({'mesh':i,'primitive':k,'target':q,'attribute':name,'mesh_name':m.get('name','')})
 for s in j.get('skins',[]):
  if 'inverseBindMatrices'in s:other.add(s['inverseBindMatrices'])
 for anim in j.get('animations',[]):
  for v in anim['samplers']:other.update([v['input'],v['output']])
 assert not set(targetmap)&other
 out=[]
 for i,keys in targetmap.items():
  a=j['accessors'][i];view=a.get('bufferView');reason=[]
  if view is None or a.get('sparse')or a.get('extensions')or a.get('componentType')!=5126 or a.get('type')!='VEC3' or a.get('normalized') or a.get('byteOffset',0)!=0:reason.append('not dedicated ordinary Float32 dense VEC3 zero offset')
  if view is None:out.append({'accessor':i,'eligible':False,'why':reason});continue
  v=V[view];nn=a['count'];n=nn*12
  if v.get('byteStride',12)!=12 or v['byteLength']!=n or len(refs[view])!=1 or refs[view][0]!=('accessors',i,'bufferView'):reason.append('not sole exact byte-owned target view')
  q=b[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']]
  if len(q)!=n:reason.append('row byte mismatch');out.append({'accessor':i,'eligible':False,'why':reason});continue
  raw=np.frombuffer(q,dtype='<u4').reshape(nn,3);fl=raw.view('<f4');assert np.isfinite(fl).all()
  bit=(raw!=0).any(1);value=(fl!=0).any(1);nz=int(bit.sum());value_nz=int(value.sum());signed_zero_rows=int((bit&~value).sum());signed_zero_components=int((raw==0x80000000).sum());indexbytes=1 if nn<=256 else 2 if nn<=65536 else 4
  new=0 if nz==0 else ((nz*indexbytes+3)//4)*4+nz*12
  savings=n-new
  # Source-only fixed independent criterion: 256 binary bytes minimum, small metadata overhead not fitted.
  eligible=not reason and savings>=256
  out.append({'accessor':i,'source_target_roles':keys,'source_view':view,'source_raw_bytes_sha256':hashlib.sha256(q).hexdigest(),'source_rows':nn,'source_value_nonzero_rows':value_nz,'source_bit_nonzero_rows':nz,'actual_signed_zero_only_rows':signed_zero_rows,'actual_signed_zero_components':signed_zero_components,'dense_raw_bytes':n,'proposed_sparse_bytes_incl_index_align':new,'max_possible_payload_delta_bytes':savings,'eligible':eligible,'why':reason if reason else ([]if eligible else ['fixed minimum payload saving256B not met'])})
 # Native semantic source animations known; no held geometry read.
 names=collections.Counter()
 for i,m in enumerate(j['meshes']):
  for n in m.get('extras',{}).get('targetNames',[]):names[n]+=1
 anim=[{'name':a['name'],'native_rot_or_pose_channel_count':len(a['channels']),'native_morph_weight_channels':sum(x['target']['path']=='weights'for x in a['channels'])}for a in j.get('animations',[])]
 eligible=[x for x in out if x.get('eligible')]
 return {'original_sha256':SHA(p),'original_file_bytes':p.stat().st_size,'original_binary_payload_bytes':len(b),'original_declared_buffer_bytes':base_size,'original_view_byte_coverage':coverage,'unreferenced_padding_bytes':base_size-coverage,'native_original_buffer_view_count':len(V),'native_original_accessor_count':len(j['accessors']),'actual_extension_used':j.get('extensionsUsed',[]),'actual_morph_unique_target_accessor_count':len(out),'actual_morph_target_total_rows':sum(x.get('source_rows',0)for x in out),'actual_bit_nonzero_target_rows':sum(x.get('source_bit_nonzero_rows',0)for x in out),'actual_numeric_nonzero_target_rows':sum(x.get('source_value_nonzero_rows',0)for x in out),'actual_signed_zero_only_rows_all':sum(x.get('actual_signed_zero_only_rows',0)for x in out),'actual_target_views_eligible_count':len(eligible),'actual_eligible_zero_all_accessors':sum(x.get('source_bit_nonzero_rows')==0 for x in eligible),'actual_eligible_dense_target_bytes':sum(x['dense_raw_bytes']for x in eligible),'actual_estimated_sparse_payload_bytes':sum(x['proposed_sparse_bytes_incl_index_align']for x in eligible),'actual_eligible_payload_saving_bytes':sum(x['max_possible_payload_delta_bytes']for x in eligible),'native_author_morph_names':dict(names),'native_animation_metadata':anim,'all_target_accessors':out,'all_no_unknown_binary_ref_schema':True}
res={k:inspect(p)for k,p in S.items()};(D/'actual-source-morph-sparse-qualification.json').write_text(json.dumps(res,indent=2)+'\n')
for k,v in res.items():print(k,{z:x for z,x in v.items()if z not in ('all_target_accessors','native_animation_metadata')})
