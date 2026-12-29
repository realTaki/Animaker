"""One actual source-known matched ring-control compression, exact native POSITION-only rebuilds."""
from source import *
import argparse,time,struct,copy
from scipy.interpolate import PchipInterpolator

def uniform(t,N):
 # Exact least-squares discrete uniform arc allocation, lexicographically first on equal float64 cost.
 n=len(t);goal=np.linspace(0.,1.,N);states={0:(0.,(0,))}
 for k in range(1,N):
  new={}
  for i in ([n-1]if k==N-1 else range(k,n-(N-k-1))):
   opts=[(cost+(t[i]-goal[k])**2,path+(i,))for j,(cost,path)in states.items()if j<i]
   if opts:new[i]=min(opts,key=lambda z:(z[0],z[1]))
  states=new
 assert n-1 in states;cost,path=states[n-1];return np.asarray(path,int),float(cost)

def interp(t,p,ids):
 z=PchipInterpolator(t[ids],p[ids],axis=0)(t);z[ids]=p[ids];assert np.isfinite(z).all();return z

def adaptive(t,p,N):
 n=len(t);ids=[0,n-1];trace=[]
 for step in range(N-2):
  y=interp(t,p,np.array(sorted(ids)));err=np.sqrt(np.mean(np.sum((y-p)**2,axis=2),axis=1));err[ids]=-np.inf;k=int(np.argmax(err));assert k not in ids and np.isfinite(err[k]);ids.append(k);trace.append({'step':step+1,'chosen_index':k,'maximum_ring_euclidean_RMS_mm':float(err[k]*1000)})
 return np.array(sorted(ids)),trace

def export(src,st,Pnew,out):
 m=st['m'];r=st['r'];a=r['p']['attributes'];pa=a['POSITION'];slots=st['rawids'];raw0=m.array(pa);raw1=raw0.copy();coord=st['rawcoords'];raw1[slots]=Pnew[coord[:,0],coord[:,1]]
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
 return {'native_source_T':Ts,'native_candidate_T':Ts,'native_position_accessor_raw_count':len(raw0),'original_target_raw_slots':len(slots),'changed_target_raw_slots':int(np.any(raw1[slots]!=raw0[slots],axis=1).sum()),'changed_native_binary_bytes':int(len(changed)),'all_nonlocal_source_raw_P_exact':True,'all_native_index_arrays_exact':True,'all_other_attribute_arrays_exact_count':attrs,'primitives_checked':prims,'native_json_only_position_bounds_changed':True,'binary_diff_only_approved_position_spans':True,'candidate_sha256':sha(out)}

def main(a):
 D=a.out;D.mkdir(parents=True,exist_ok=True);q=a.qualification;rec=json.loads((q/'qualification.json').read_text());assert rec['qualified'] and not rec['candidate_created'] and not rec['control_knots_selected'];result={}
 for name,src in [('Miku39s',a.miku),('Kimi',a.kimi)]:
  sd=D/name;sd.mkdir(exist_ok=True);st=geometry(name,src);z=q/'private'/f'{name}-source-roster.npz';assert sha(z)==rec['source_targets'][name]['private_source_roster_sha256'];zz=np.load(z);P=st['P4'];t=st['t'];assert np.array_equal(P,zz['native_P4'])and np.array_equal(t,zz['station_t']) and np.array_equal(zz['raw_ids'],st['rawids']);result[name]={}
  for arm in ('A','B'):
   start=time.monotonic();selection_start=time.monotonic()
   if arm=='A':ids,cost=uniform(t,NATIVE_CONTROL_N);history={'uniform_arc_squared_discrepancy':cost}
   else:ids,trace=adaptive(t,P,NATIVE_CONTROL_N);history={'ten_source_only_station_choices':trace}
   sel_s=time.monotonic()-selection_start;fit_start=time.monotonic();dense=interp(t,P,ids);dense=np.asarray(dense,dtype='<f4').astype(float);dense[ids]=P[ids];fit_s=time.monotonic()-fit_start
   assert len(ids)==NATIVE_CONTROL_N and ids[0]==0 and ids[-1]==len(P)-1 and np.all(np.diff(ids)>0) and np.array_equal(dense[ids],P[ids]);assert np.array_equal(dense[[0,-1]],P[[0,-1]])
   private=sd/f'{arm}-controls.npz';np.savez_compressed(private,ids=ids,station_t=t[ids],controls=P[ids],dense=dense)
   candidate=sd/f'{arm}.vrm';e=export(src,st,dense,candidate);result[name][arm]={'source_sha256':SOURCES[name]['sha'],'candidate_sha256':e['candidate_sha256'],'private_source_roster_sha256':sha(z),'private_controls_sha256':sha(private),'native_control_station_count':len(ids),'coordinate_controls':int(P[ids].size),'original_dense_physical_coordinates':P.size,'actual_target_T_unchanged':len(st['faceids']),'source_selection_elapsed_s':sel_s,'dense_interpolation_elapsed_s':fit_s,'native_export_elapsed_s':time.monotonic()-start-sel_s-fit_s,'private_source_selection_history':history,'exact_original_anchors_and_endpoints':True,'native_export':e}
   print(name,arm,'candidate built',e['candidate_sha256'],'T',len(st['faceids']),'control_count',len(ids),'source-only selection_seconds',sel_s,flush=True)
 dump(D/'candidate-receipt.json',{'qualification_hash':sha(q/'qualification.json'),'candidate_pairs':result,'held_view_or_contact_eval_run':False})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('miku');p.add_argument('kimi');p.add_argument('qualification',type=Path);p.add_argument('out',type=Path);main(p.parse_args())
