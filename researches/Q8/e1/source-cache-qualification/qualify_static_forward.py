"""Source-only actual 41-row forward parity/time. No inverse or held acquisition."""
import sys,time,ctypes as ct,json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent
sys.path.insert(0,str(R))
from inverse_solver import Cache,SIZE # reuse EXACT existing measure(), no Cache.__init__/direct/fit
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
AH=lambda p:hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
def emit(p,data):
 with Path(p).open('x')as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
def bits(a,b):
 return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def empty():
 dep=np.full((SIZE,SIZE),-np.inf);hit=np.full((SIZE,SIZE),-1,np.int32)
 return dep,hit,hit.copy()
def project(d,c,i):
 # exact original Cache.raster projection; no numerical substitution.
 return np.ascontiguousarray(d[f'{i}Q']+np.einsum('v,vnd->nd',c,d[f'{i}B'],optimize=False),float)
def invoke_ref(f,d,q,i,a):
 F=d[f'{i}F'];G=d[f'{i}G'];dep,hit,z=a
 f(SIZE,q.ctypes.data,F.ctypes.data,len(F),G.ctypes.data,dep.ctypes.data,hit.ctypes.data,z.ctypes.data)
def invoke_idx(f,d,q,i,a,ids):
 assert ids.dtype==np.int32 and ids.flags.c_contiguous
 F=d[f'{i}F'];G=d[f'{i}G'];dep,hit,z=a;stats=np.zeros(2,np.uint64)
 f(SIZE,q.ctypes.data,F.ctypes.data,len(ids),G.ctypes.data,ids.ctypes.data,dep.ctypes.data,hit.ctypes.data,z.ctypes.data,stats.ctypes.data)
 return stats
class RecordedReference(Cache):
 # Original measure() unchanged; baseline raster identical except record output arrays/timing.
 def __init__(self,d,f):self.d=d;self.f=f
 def raster(self,c,i):
  t=time.monotonic();q=project(self.d,c,i);a=empty();invoke_ref(self.f,self.d,q,i,a)
  self.records[i]=a;self.raster_seconds[i]=time.monotonic()-t
  return a[2]
 def run(self,c):
  self.records={};self.raster_seconds={};self.stats={}
  t=time.monotonic();f=self.measure(c)
  assert f is not None and f.shape==(73,) and np.isfinite(f).all() and len(self.records)==3
  return f,self.records.copy(),self.raster_seconds.copy(),self.stats.copy(),time.monotonic()-t
class RecordedCached(RecordedReference):
 def __init__(self,d,f):
  super().__init__(d,f);self.static={}
  self.reverse=False
  for i in range(3):
   F=d[f'{i}F'];B=d[f'{i}B'];q=project(d,np.zeros(4),i)
   assert np.isfinite(q).all() and np.isfinite(B).all()
   mobile=np.any(B!=0,axis=(0,2))[F].any(1)
   ids=np.flatnonzero(~mobile).astype(np.int32);moving=np.flatnonzero(mobile).astype(np.int32)
   assert len(ids)+len(moving)==len(F) and np.array_equal(np.sort(np.r_[ids,moving]),np.arange(len(F)))
   vertices=np.unique(F[ids]);a=empty();stats=invoke_idx(f,d,q,i,a,ids)
   self.static[i]={'a':a,'cache_q':q[vertices].copy(),'vertices':vertices,'moving':moving,
                   'reverse':moving[::-1].copy(),'static_count':len(ids),'dynamic_count':len(moving),
                   'static_tie_stats':stats.tolist()}
 def raster(self,c,i):
  t=time.monotonic();q=project(self.d,c,i);s=self.static[i]
  # Literal bit equality of every static face vertex, including signed zero;
  # no implicit fallback on unknown coordinates.
  assert np.isfinite(q).all() and bits(q[s['vertices']],s['cache_q']), 'Static projected points not bit-identical'
  a=tuple(x.copy()for x in s['a'])
  stats=invoke_idx(self.f,self.d,q,i,a,s['reverse' if self.reverse else 'moving'])
  self.records[i]=a;self.raster_seconds[i]=time.monotonic()-t;self.stats[i]=stats.tolist()
  return a[2]
def compare(a,b):
 f,views,*_=a;g,other,*_=b
 d={'feature_bits_equal':bits(f,g),'max_feature_difference':float(np.max(np.abs(f-g))), 'views':[]}
 for i in range(3):
  x=views[i];y=other[i]
  d['views'].append({'view':i,'depth_bits_equal':bits(x[0],y[0]),'original_face_ids_equal':bits(x[1],y[1]),'owner_bits_equal':bits(x[2],y[2]),
    'depth_sha256':AH(x[0]),'original_face_id_sha256':AH(x[1]),'owner_sha256':AH(x[2]),
    'cover_pixel_count':int(np.count_nonzero(x[1]>=0))})
 d['exact']=d['feature_bits_equal']and all(v['depth_bits_equal']and v['original_face_ids_equal']and v['owner_bits_equal']for v in d['views'])
 return d
t_start=time.monotonic()
expected_source='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
assert H(R/'source.glb')==expected_source
assert H(R/'Q8-E1-STOP-HANDOFF.sha256')=='583ab3e8ace5f56cc70f2e664434b73319a9d172cfb28f4dad08433293488701'
assert H(R/'run-final-receipt.json')=='b4f0b36929ad2719845b6862672991a1c3068d4b95f2b1c5b6d5cab5932b50b0'
assert not any((R/p).exists()for p in ('held-candidates.json','B-ridge-model.npy','evaluation-private','candidate-output-freeze.json','pure-A-calibration.json'))
t=time.monotonic();payload=J(R/'inverse-input/pure-data.json');receipt=J(R/'inverse-input/cache-receipt.json')
assert H(R/'inverse-input/pure-data.json')==receipt['pure_data_sha256']
assert H(R/'inverse-input/native-decoder-73.npz')==receipt['decoder_cache_sha256']
with np.load(R/'inverse-input/native-decoder-73.npz',allow_pickle=False) as nz:
 d={k:np.ascontiguousarray(nz[k])if nz[k].ndim else nz[k]for k in nz.files}
old=ct.CDLL(str(R/'owner_raster.so')).owner_raster
old.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p];old.restype=None
new=ct.CDLL(str(D/'indexed_owner_raster.so')).indexed_owner_raster
new.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p];new.restype=None
shared_setup=time.monotonic()-t
src=payload['rows']
assert len(src)==41 and sum(a['split']=='train'for a in src)==21 and sum(a['split']=='development'for a in src)==20
assert set(a['pure_clip']for a in src)=={'neutral','Joyful smile','Natural blink','Closed-lip smile','Calm gaze'}
assert all(len(a['feature'])==73 and len(a['author_coeff'])==4 and all(0<=v<=1 for v in a['author_coeff'])and sum(v!=0 for v in a['author_coeff'])<=1 for a in src)
reference=RecordedReference(d,old)
t=time.monotonic();fast=RecordedCached(d,new);static_build=time.monotonic()-t
counts=[{'view':i,'static_faces':s['static_count'],'dynamic_faces':s['dynamic_count'],'static_equal_depth_events':s['static_tie_stats'][0],'static_earlier_id_replacements':s['static_tie_stats'][1]}for i,s in fast.static.items()]
assert [x['static_faces']for x in counts]==[76079,74720,25354] and [x['dynamic_faces']for x in counts]==[16849,16849,15237]
rows=[]
with (D/'pure-forward-rows.jsonl').open('x',buffering=1)as log:
 for j,obs in enumerate(src):
  c=np.asarray(obs['author_coeff'],float);fast.reverse=False
  # Fixed alternating source row order mitigates timing drift; same original measure.
  if j%2:a=fast.run(c);b=reference.run(c)
  else:b=reference.run(c);a=fast.run(c)
  fast.reverse=True;rev=fast.run(c);fast.reverse=False
  ab=compare(b,a);br=compare(b,rev)
  src_err=float(np.max(np.abs(b[0]-np.asarray(obs['feature']))))
  row={'index':j,'split':obs['split'],'pure_clip':obs['pure_clip'],'author_coeff':obs['author_coeff'],
   'pair_order':'fast_then_reference'if j%2 else 'reference_then_fast','old_source_table_max_difference':src_err,
   'cached_vs_reference':ab,'reverse_mobile_vs_reference':br,
   'reference_wall_s':b[4],'cached_wall_s':a[4],'reverse_mobile_wall_s':rev[4],
   'reference_raster_s':sum(b[2].values()),'cached_raster_s':sum(a[2].values()),
   'reference_feature_and_other_s':b[4]-sum(b[2].values()),'cached_feature_and_other_s':a[4]-sum(a[2].values()),
   'cached_mobile_tie_stats':a[3],'reverse_mobile_tie_stats':rev[3]}
  rows.append(row);log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
  print('actual pure source row',j,'exact',ab['exact'],br['exact'],'source_max',src_err,'reference_s',b[4],'cached_s',a[4],flush=True)
  assert ab['exact']and br['exact']and src_err<=1e-12, 'Exact same-input parity/source table gate failed, no fallback'
assert len(rows)==41
rb=np.array([r['reference_wall_s']for r in rows]);rf=np.array([r['cached_wall_s']for r in rows])
ratios=rf/rb;sum_ratio=(static_build+float(rf.sum()))/float(rb.sum())
tie=sum(v[0]for r in rows for v in r['reverse_mobile_tie_stats'].values())
replace=sum(v[1]for r in rows for v in r['reverse_mobile_tie_stats'].values())
gates={'exact_41_same_input_features_and_all_123_raw_depth_id_owner':all(r['cached_vs_reference']['exact']for r in rows),
 'exact_41_reverse_mobile_face_order_same_123_views':all(r['reverse_mobile_vs_reference']['exact']for r in rows),
 'original_41_pure_source_feature_table_within_1e-12':all(r['old_source_table_max_difference']<=1e-12 for r in rows),
 'actual_equal_depth_mobile_tie_and_earlier_original_id_witness':tie>0 and replace>0,
 'median_paired_wall_ratio_at_most_.80':float(np.median(ratios))<=.80,
 'total_41_queries_plus_static_cold_build_ratio_at_most_.85':sum_ratio<=.85}
result={'scope':'Source-only exact same-input forward reuse, neither estimator trained/evaluated. Existing pure rows only, no held or new fit. Original per-view face index in frozen ascending source face list, no global topology change.',
 'source_sha256':H(R/'source.glb'),'original_cache_receipt_sha256':H(R/'inverse-input/cache-receipt.json'),
 'original_reference_binary_sha256':H(R/'owner_raster.so'),'new_indexed_binary_sha256':H(D/'indexed_owner_raster.so'),
 'pure_rows_sha256':H(D/'pure-forward-rows.jsonl'),'actual_source_counts':counts,'rows':len(rows),
 'shared_input_load_and_library_setup_s':shared_setup,'static_cache_build_s':static_build,
 'reference_first_cold_query_s':float(rb[0]),'cached_first_query_plus_static_build_s':float(rf[0])+static_build,
 'reference_median_s':float(np.median(rb)),'cached_median_s':float(np.median(rf)),
 'reference_p95_s':float(np.percentile(rb,95)),'cached_p95_s':float(np.percentile(rf,95)),
 'actual_median_paired_ratio':float(np.median(ratios)),'reference_total_41_s':float(rb.sum()),'cached_total_41_plus_static_build_s':float(rf.sum())+static_build,
 'actual_total_ratio_including_cold_cache':sum_ratio,'reverse_mobile_equal_depth_events':tie,'reverse_mobile_earlier_id_replacements':replace,
 'reference_raster_total_s':sum(r['reference_raster_s']for r in rows),'cached_raster_total_s':sum(r['cached_raster_s']for r in rows),
 'reference_feature_and_other_total_s':sum(r['reference_feature_and_other_s']for r in rows),'cached_feature_and_other_total_s':sum(r['cached_feature_and_other_s']for r in rows),
 'descriptive_1620_forward_trial_p95_projection_s_not_runtime_guarantee':1620*float(np.percentile(rf,95))+static_build,'actual_source_unchanged':H(R/'source.glb')==expected_source,
 'gates':gates,'qualified':all(gates.values()),'actual_wall_s':time.monotonic()-t_start,'no_B_no_candidate_no_held':True}
assert not any((R/p).exists()for p in ('held-candidates.json','B-ridge-model.npy','evaluation-private','candidate-output-freeze.json','pure-A-calibration.json'))
emit(D/'qualification-result.json',result)
print(json.dumps(result,indent=2),flush=True)
