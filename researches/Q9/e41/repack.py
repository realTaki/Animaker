"""Single exact compact source morph storage candidate per actual role; no numeric delta edits."""
import json,copy,time
from common import *
def main():
 start=time.monotonic();qual=json.loads((D/'actual-source-morph-sparse-qualification.json').read_text());results={};expected={}
 for role,p in S.items():
  t=time.monotonic();q=qual[role];assert sha(p)==q['original_sha256'];j,b=read(p);z=copy.deepcopy(j);sel={v['accessor']:v for v in q['all_target_accessors']if v['eligible']};removed={v['source_view']for v in sel.values()}
  # Source dedicated refs qualification reread, no unknown/mixed ownership accepted.
  rr={}
  for pa,v in refs(j):rr.setdefault(v,[]).append(pa)
  for i,v in sel.items():
   assert rr[v['source_view']]==[('accessors',i,'bufferView')]
   assert sha_bytes(packed(j,b,v['source_view']))==v['source_raw_bytes_sha256']
   a=z['accessors'][i];a.pop('bufferView');a.pop('byteOffset',None)
  o=[];new=bytearray();m={};viewhash={}
  def add(data,template=None):
   while len(new)%4:new.append(0)
   a=copy.deepcopy(template)if template is not None else {'buffer':0}
   a['byteOffset']=len(new);a['byteLength']=len(data);i=len(o);o.append(a);new.extend(data);return i
  for i,v in enumerate(j['bufferViews']):
   if i in removed:continue
   data=packed(j,b,i);m[i]=add(data,v);viewhash[str(i)]={'new_view':m[i],'sha256':sha_bytes(data)}
  # Existing known live refs only; after selected dense buffer references removed, all remappable.
  z['bufferViews']=o
  remap(z,m)
  sparse={}
  for i,v in sel.items():
   raw=raw_accessor(j,b,i);assert raw.dtype==np.dtype('<f4')and raw.shape[1]==3;ids=np.flatnonzero((raw.view('<u4')!=0).any(1));assert len(ids)==v['source_bit_nonzero_rows'];assert sha_bytes(raw.tobytes())==v['source_raw_bytes_sha256']
   if not len(ids):
    sparse[str(i)]={'rows':len(raw),'retained_bit_nonzero_rows':0,'implicit_zero':True,'new_payload_bytes':0};continue
   typ=5121 if len(raw)<=256 else 5123 if len(raw)<=65536 else 5125;ib=np.ascontiguousarray(ids,TYPE[typ]).tobytes();db=np.ascontiguousarray(raw[ids]).tobytes();i0=add(ib);i1=add(db)
   z['accessors'][i]['sparse']={'count':len(ids),'indices':{'bufferView':i0,'componentType':typ},'values':{'bufferView':i1}}
   sparse[str(i)]={'rows':len(raw),'retained_bit_nonzero_rows':len(ids),'implicit_zero':False,'index_component_type':typ,'sparse_indices_view':i0,'sparse_values_view':i1,'new_payload_bytes':((len(ib)+3)//4)*4+len(db)}
  z['bufferViews']=o
  path=D/f'private-{role}-B.glb';write(path,z,new);zz,bb=read(path)
  # Independent raw typed data equality for every original accessor, including actual converted.
  assert len(j['accessors'])==len(zz['accessors']);raw_hashes={}
  for i,a0 in enumerate(j['accessors']):
   old=raw_accessor(j,b,i);nv=raw_accessor(zz,bb,i);assert old.dtype==nv.dtype and old.shape==nv.shape and old.tobytes()==nv.tobytes(),(role,i)
   raw_hashes[str(i)]=sha_bytes(old.tobytes())
   if i in sel:
    e=copy.deepcopy(a0);f=copy.deepcopy(zz['accessors'][i])
    for k in ('bufferView','byteOffset','sparse'):e.pop(k,None);f.pop(k,None)
    assert e==f
   else:
    aa=copy.deepcopy(a0);remap(aa,m);assert aa==zz['accessors'][i]
  # All included original preserved views bytes equal, with only new offsets/count layout.
  for i,v in sorted(m.items()):
   assert packed(j,b,i)==packed(zz,bb,v)
   u0=copy.deepcopy(j['bufferViews'][i]);u1=copy.deepcopy(zz['bufferViews'][v]);u0.pop('byteOffset',None);u1.pop('byteOffset',None);assert u0==u1
  for key in j:
   if key in ('bufferViews','buffers','accessors'):continue
   old=copy.deepcopy(j[key]);remap(old,m);assert old==zz[key],key
  # Original accessor IDs preserved; image byte identity through remap checked explicitly.
  images=[]
  for im in j.get('images',[]):
   if 'bufferView'in im:
    v=im['bufferView'];images.append({'source_view':v,'new_view':m[v],'sha256':sha_bytes(packed(j,b,v))});assert packed(j,b,v)==packed(zz,bb,m[v])
  se=sum(v['new_payload_bytes']for v in sparse.values());de=sum(v['dense_raw_bytes']for v in sel.values())
  results[role]={'source_sha256':sha(p),'B_sha256':sha(path),'old_file_bytes':p.stat().st_size,'new_file_bytes':path.stat().st_size,'old_binary_bytes':len(b),'new_binary_bytes':len(bb),'eligible_source_target_attrs':len(sel),'eligible_implicit_zero_accessors':sum(v['implicit_zero']for v in sparse.values()),'actual_selected_dense_bytes':de,'actual_selected_sparse_payload_plus_index_align':se,'actual_selected_payload_savings_bytes':de-se,'actual_all_original_accessor_raw_bit_exact':len(raw_hashes),'all_original_morph_raw_bit_exact':q['actual_morph_unique_target_accessor_count'],'all_other_view_raw_bytes_exact':len(m),'all_source_image_view_bytes_exact':len(images),'source_unchanged_metadata_and_semantics_exact':True,'actual_repack_s':time.monotonic()-t,'actual_converted_source_accessors':sparse}
  expected[role]={'all_raw_accessor_sha256':raw_hashes,'preserved_view_raw_sha_and_index_map':viewhash,'actual_unchanged_image_raw_sha256':images}
  if time.monotonic()-start>300:raise RuntimeError('STOP repack wall cap')
 (D/'native-repack-receipt.json').write_text(json.dumps(results,indent=2)+'\n');(D/'exact-native-array-and-view-identity.json').write_text(json.dumps(expected,indent=2)+'\n');print(json.dumps(results,indent=2))
if __name__=='__main__':main()
