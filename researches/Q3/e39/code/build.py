"""One actual native VRM local physical apex conversion; original source unchanged."""
from source import *
import argparse,time,struct
from copy import deepcopy
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('qualification',type=Path);p.add_argument('out',type=Path);a=p.parse_args();D=a.out;D.mkdir(parents=True,exist_ok=True);t=time.monotonic();Q=a.qualification;q=json.loads((Q/'qualification.json').read_text());assert q['qualified'] and q['actual_candidate_geometry_created'] is False and sha(Q/'private-source-local-roster.json')==q['private_original_roster_sha256']
roster=json.loads((Q/'private-source-local-roster.json').read_text());m,rows,*_=source(a.source);r=next(z for z in rows if z['name']=='Hair/0');prim=r['p'];at=prim['attributes'];pa=at['POSITION'];ia=prim['indices'];P=m.array(pa).copy();F=m.triangles(r['name'],prim);Pnew=P.copy()
removed=[];slots=[];caps=[]
for z in roster:
 ids=np.array(z['cap_raw_slots']);v=np.unique(P[ids],axis=0);cent=np.asarray(v.mean(0),dtype='<f4').astype(float);Pnew[ids]=cent;slots.extend(ids.tolist());removed.extend(z['combinatorial_expected_deleted_faces'])
 caps.append({'owner':z['owner'],'raw_endpoint_slots':len(ids),'old_distinct_physical_endpoint_points':len(v),'new_distinct_physical_endpoint_points':len(np.unique(Pnew[ids],axis=0)),'raw_bind_displacement_max_mm':float(np.linalg.norm(Pnew[ids]-P[ids],axis=1).max()*1000),'removed_T':len(z['combinatorial_expected_deleted_faces'])})
assert len(set(slots))==len(slots)==18 and len(set(removed))==len(removed)==10
keep=np.ones(len(F),bool);keep[removed]=False;Fnew=F[keep]
# Exact physical duplicates imply deleted local face degenerate in physical positions, not raw UV indexing.
A=Pnew[F];dead=np.any(np.all(A==np.roll(A,1,axis=1),axis=2),axis=1);assert np.all(dead[removed]);assert not np.any(dead & keep & np.isin(np.arange(len(F)),np.r_[tuple([z['original_cap_faces']for z in roster])]))
assert np.array_equal(Pnew[np.setdiff1d(np.arange(len(P)),slots)],P[np.setdiff1d(np.arange(len(P)),slots)])
raw=Path(a.source).read_bytes();magic,ver,total=struct.unpack_from('<4sII',raw);assert (magic,ver,total)==(b'glTF',2,len(raw))
off=12;n,tg=struct.unpack_from('<I4s',raw,off);assert tg==b'JSON';orig_doc=json.loads(raw[off+8:off+8+n]);off+=8+n
n,tg=struct.unpack_from('<I4s',raw,off);assert tg==b'BIN\x00' and off+8+n==len(raw);oldbin=raw[off+8:];buff=bytearray(oldbin);doc=deepcopy(orig_doc)
ap=doc['accessors'][pa];ai=doc['accessors'][ia];pb=doc['bufferViews'][ap['bufferView']];ib=doc['bufferViews'][ai['bufferView']]
po=pb['byteOffset']+ap.get('byteOffset',0);io=ib['byteOffset']+ai.get('byteOffset',0)
# Only actual 18 endpoint raw POSITION rows touched, original unrelated binary bytes untouched.
for s in slots:buff[po+s*12:po+(s+1)*12]=np.asarray(Pnew[s],dtype='<f4').tobytes()
# Preserve original surviving index triples in original order, shorten accessor only; remaining unused bin bytes retained.
rawI=np.asarray(Fnew,dtype='<u4').tobytes();buff[io:io+len(rawI)]=rawI;ai['count']=Fnew.size
for k,fn in [('min',np.min),('max',np.max)]:
 if k in ap and not np.array_equal(fn(P,axis=0),fn(Pnew,axis=0)):ap[k]=fn(Pnew,axis=0).tolist()
 if k in ai:ai[k]=[int(fn(Fnew))]
j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode('utf-8');j+=b' '*((-len(j))%4);size=12+8+len(j)+8+len(buff)
out=D/'candidate.vrm';out.write_bytes(struct.pack('<4sII',b'glTF',2,size)+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buff),b'BIN\x00')+buff)
# Verify source byte changes only legal packed endpoint coordinate and shortened surviving original I spans.
diff=np.flatnonzero(np.frombuffer(oldbin,dtype='u1')!=np.frombuffer(buff,dtype='u1'));allowed=np.zeros(len(buff),bool)
for s in slots:allowed[po+12*s:po+12*(s+1)]=True
allowed[io:io+len(rawI)]=True;assert np.all(allowed[diff])
b=PosedGLB(out);P1=b.array(pa);F1=b.triangles(r['name'],prim);assert np.array_equal(P1,Pnew) and np.array_equal(F1,Fnew)
# Exact entire raw attributes / surviving I for every source primitive; JSON changes allowed only accessor metadata.
attrs=0;primcount=0
for n,k,name,p0 in m.surfaces():
 primcount+=1
 for key,acc in p0['attributes'].items():
  if name==r['name']and key=='POSITION':continue
  assert np.array_equal(m.array(acc),b.array(acc)),(name,key);attrs+=1
 if name!=r['name']:assert np.array_equal(m.triangles(name,p0),b.triangles(name,p0)),name
assert doc==b.doc
j1=deepcopy(doc);j1['accessors'][pa]=orig_doc['accessors'][pa];j1['accessors'][ia]=orig_doc['accessors'][ia];assert j1==orig_doc
rec={'source_sha256':SHA,'candidate_sha256':sha(out),'qualification_sha256':sha(Q/'qualification.json'),'private_source_roster_sha256':q['private_original_roster_sha256'],'changed_position_row_count':len(slots),'raw_vertex_buffer_count_unchanged':len(P),'source_Hair0_T':len(F),'candidate_Hair0_T':len(F1),'removed_T':len(removed),'all_nonendpoint_raw_P_exact':True,'all_original_surviving_raw_indices_exact_order':True,'all_other_full_source_attribute_arrays_exact_count':attrs,'all_native_scene_primitives_checked_count':primcount,'json_changes_only_approved_accessor_metadata':True,'binary_diff_only_approved_spans':True,'changed_binary_bytes':int(len(diff)),'caps':caps,'actual_build_seconds':time.monotonic()-t}
dump(D/'candidate-receipt.json',rec)
dump(D/'private-face-index-map.json',{'surviving_original_face_rows':np.flatnonzero(keep).tolist(),'removed_original_face_rows':sorted(removed),'endpoint_raw_slots':slots})
print(rec,flush=True)
