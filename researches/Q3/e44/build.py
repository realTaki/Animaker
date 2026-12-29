"""Native original file custody: splice one frozen interior prediction only; no frame computation or hidden orientation use."""
from native import *
import argparse,time,struct,copy
def export(src,st,Pnew,out):
 m=st['m'];r=st['r'];a=r['p']['attributes'];pa=a['POSITION'];coords=st['rawcoords'];sel=(coords[:,0]>=2)&(coords[:,0]<len(Pnew)-2);slots=st['rawids'][sel];raw0=m.array(pa);raw1=raw0.copy();coord=coords[sel];raw1[slots]=Pnew[coord[:,0],coord[:,1]]
 assert np.array_equal(raw1[slots],np.asarray(raw1[slots],dtype='<f4').astype(float))
 assert np.array_equal(raw0[np.setdiff1d(np.arange(len(raw0)),slots)],raw1[np.setdiff1d(np.arange(len(raw0)),slots)])
 raw=Path(src).read_bytes();magic,ver,total=struct.unpack_from('<4sII',raw);assert (magic,ver,total)==(b'glTF',2,len(raw));off=12;n,tg=struct.unpack_from('<I4s',raw,off);assert tg==b'JSON';j0=raw[off+8:off+8+n];doc0=json.loads(j0);off=off+8+n;n,tg=struct.unpack_from('<I4s',raw,off);assert tg==b'BIN\x00' and off+8+n==len(raw);oldbin=raw[off+8:];buf=bytearray(oldbin);doc=copy.deepcopy(doc0);ac=doc['accessors'][pa];bv=doc['bufferViews'][ac['bufferView']];stride=bv.get('byteStride',12);start=bv.get('byteOffset',0)+ac.get('byteOffset',0)
 for k in slots:buf[start+k*stride:start+k*stride+12]=np.asarray(raw1[k],dtype='<f4').tobytes()
 for key,fn in [('min',np.min),('max',np.max)]:
  if key in ac and not np.array_equal(fn(raw0,axis=0),fn(raw1,axis=0)):ac[key]=fn(raw1,axis=0).tolist()
 js=j0 if doc==doc0 else json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();js+=b' '*((-len(js))%4);size=12+8+len(js)+8+len(buf);out.write_bytes(struct.pack('<4sII',b'glTF',2,size)+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\x00')+buf)
 changed=np.flatnonzero(np.frombuffer(oldbin,'u1')!=np.frombuffer(buf,'u1'));allowed=np.zeros(len(buf),bool)
 for k in slots:allowed[start+k*stride:start+k*stride+12]=True
 assert np.all(allowed[changed]);newm=PosedGLB(out);assert np.array_equal(newm.array(pa),raw1);rows=0;attrs=0;prims=0;Ts=0
 for nd,k,name,prim in m.surfaces():
  prims+=1;f=m.triangles(name,prim);assert np.array_equal(f,newm.triangles(name,prim));Ts+=len(f)
  for key,acc in prim['attributes'].items():
   if acc==pa:continue
   assert np.array_equal(m.array(acc),newm.array(acc));attrs+=1
  for target in prim.get('targets',[]):
   for acc in target.values():assert np.array_equal(m.array(acc),newm.array(acc))
 assert doc==newm.doc;normdoc=copy.deepcopy(doc);normdoc['accessors'][pa]=doc0['accessors'][pa];assert normdoc==doc0
 return {'native_source_T':Ts,'native_candidate_T':Ts,'native_position_accessor_raw_count':len(raw0),'original_target_interior_raw_slots':len(slots),'changed_target_raw_slots':int(np.any(raw1[slots]!=raw0[slots],axis=1).sum()),'changed_native_binary_bytes':int(len(changed)),'all_nonlocal_source_raw_P_exact':True,'all_native_index_arrays_exact':True,'all_other_attribute_arrays_exact_count':attrs,'primitives_checked':prims,'native_json_only_position_bounds_changed':True,'binary_diff_only_approved_position_spans':True,'candidate_sha256':sha(out)}

def main(args):
 out=args.out;out.mkdir(parents=True,exist_ok=True);q=json.loads((args.qualification/'qualification.json').read_text());assert q['qualified'] and not q['candidate_fit'];receipt={}
 for name,src in [('Pee-AvatarSample-A',args.pee),('Miry-imagine-anime',args.miry)]:
  s=geometry(name,src);ratio=q['actual_sources'][name];P=s['P4'];domain=np.arange(2,len(P)-2);receipt[name]={};D=out/name;D.mkdir(exist_ok=True)
  for arm in ('A','B'):
   t0=time.monotonic();pred=args.predictions/name/f'{arm}.npz';rr=json.loads(pred.with_suffix('.json').read_text());assert sha(pred)==rr['prediction_sha256'] and rr['common_source_input_sha256']==ratio['common_frame_input_sha256'] and not rr['original_source_or_evaluator_truth_loaded'];z=np.load(pred);assert np.array_equal(z['domain_rows'],domain)
   dense=P.copy();dense[domain]=np.asarray(z['predicted_native_interior_P'],'<f4').astype(float);assert np.max(abs(dense[domain[0]]-P[domain[0]]))<=1e-7;dense[domain[0]]=P[domain[0]] # exact common initial native source anchor; no later hidden target fitting
   assert np.array_equal(dense[:2],P[:2])and np.array_equal(dense[-2:],P[-2:])and np.array_equal(dense[2],P[2]);dst=D/f'{arm}.vrm';e=export(src,s,dense,dst);receipt[name][arm]={'candidate_sha256':e['candidate_sha256'],'source_sha256':ratio['actual_source_sha256'],'prediction_sha256':sha(pred),'actual_common_frame_input_sha256':rr['common_source_input_sha256'],'native_export':e,'exact_source_initial_and_four_external_rows_preserved':True,'native_export_elapsed_s':time.monotonic()-t0};print(name,arm,e['candidate_sha256'],e['native_source_T'],flush=True)
 dump(out/'candidate-receipt.json',{'qualification_sha256':sha(args.qualification/'qualification.json'),'actual_native_candidate_pairs':receipt,'original_source_hidden_frame_or_new_view_eval_run':False})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('pee');p.add_argument('miry');p.add_argument('qualification',type=Path);p.add_argument('predictions',type=Path);p.add_argument('out',type=Path);main(p.parse_args())
