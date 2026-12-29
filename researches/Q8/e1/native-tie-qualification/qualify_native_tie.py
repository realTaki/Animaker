"""Source-native diagnostic registered pixel; no fit/held/new geometry or original41 rerun."""
import ctypes as ct,json,hashlib,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent;S=512
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
AH=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x')as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def bits(a,b):return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def empty():
 dep=np.full((S,S),-np.inf);hit=np.full((S,S),-1,np.int32);return dep,hit,hit.copy()
def project(d,c,i):
 return np.ascontiguousarray(d[f'{i}Q']+np.einsum('v,vnd->nd',c,d[f'{i}B'],optimize=False),float)
def ref(q,F,G,a):
 z,h,g=a;REF(S,q.ctypes.data,F.ctypes.data,len(F),G.ctypes.data,z.ctypes.data,h.ctypes.data,g.ctypes.data)
def indexed(q,F,G,ids,a):
 assert ids.dtype==np.int32 and ids.flags.c_contiguous
 z,h,g=a;stats=np.zeros(2,np.uint64)
 IDX(S,q.ctypes.data,F.ctypes.data,len(ids),G.ctypes.data,ids.ctypes.data,z.ctypes.data,h.ctypes.data,g.ctypes.data,stats.ctypes.data)
 return stats.tolist()
def payload_at(a,x,y):
 z,h,g=a;v=float(z[y,x])
 return {'depth_hex':z[y,x].tobytes().hex(),'depth_m':v if np.isfinite(v) else None,'original_face_id':int(h[y,x]),'owner':int(g[y,x])}
def array_comparison(a,b):
 return {'depth_bits_exact':bits(a[0],b[0]),'original_face_id_bits_exact':bits(a[1],b[1]),'owner_bits_exact':bits(a[2],b[2])}
def area(q,F):
 a,b,c=q[F].transpose(1,0,2)
 return (b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
def native_visibility(q,F,anchor):
 # Source-only continuous ray at actual vertex, no test of bit equality, index
 # tie or winner. Fixed tolerances match original coverage and degree gate.
 x,y,z=q[anchor];XYZ=q[F]
 pick=(XYZ[:,:,0].min(1)<=x)&(XYZ[:,:,0].max(1)>=x)&(XYZ[:,:,1].min(1)<=y)&(XYZ[:,:,1].max(1)>=y)
 A,B,C=XYZ[pick].transpose(1,0,2)
 den=(B[:,0]-A[:,0])*(C[:,1]-A[:,1])-(B[:,1]-A[:,1])*(C[:,0]-A[:,0])
 good=abs(den)>1e-12;A,B,C,den=A[good],B[good],C[good],den[good]
 if len(den)==0:return False,None,0
 u=((C[:,0]-B[:,0])*(y-B[:,1])-(C[:,1]-B[:,1])*(x-B[:,0]))/den
 v=((A[:,0]-C[:,0])*(y-C[:,1])-(A[:,1]-C[:,1])*(x-C[:,0]))/den
 w=1-u-v
 inside=np.minimum(np.minimum(u,v),w)>=-1e-9
 depth=u*A[:,2]+v*B[:,2]+w*C[:,2]
 if not inside.any():return False,None,0
 delta=float(np.max(depth[inside])-z)
 return abs(delta)<=1e-8,delta,int(inside.sum())
def geometry_pair_roster(q,F,G,mobile,stratum):
 # Real semantic head owner group 13, nondegenerate true projected third
 # corner, away from original frame boundaries. No visibility/tie outcome in rank.
 ar=np.abs(area(q,F));valid=(G==13)&(ar>=1e-8)
 V=F[:,2];pairs={}
 inds=np.flatnonzero(valid)
 for k in inds:
  v=int(V[k]);p=q[v]
  if not (3<=p[0]<=S-3 and 3<=p[1]<=S-3):continue
  pairs.setdefault(v,[]).append(int(k))
 roster=[]
 for v,ff in pairs.items():
  cand=[]
  for ia,a in enumerate(ff):
   for b in ff[ia+1:]:
    if (stratum=='mobile/mobile'and mobile[a]and mobile[b])or(stratum=='static/mobile'and mobile[a]and not mobile[b]):
     cand.append((-min(float(ar[a]),float(ar[b])),a,b))
  if cand:
   score,a,b=min(cand);roster.append((score,v,a,b))
 # At most 40 anchors subjected to actual continuous source visibility per design stratum.
 return sorted(roster),len(roster)
def qualify_fixed(q,F,G,mobile,v,a,b,stratum):
 if not (0<=v<len(q)and 0<=a<b<len(F)):return 'invalid frozen local IDs',None
 if int(F[a,2])!=v or int(F[b,2])!=v or int(G[a])!=13 or int(G[b])!=13:return 'not two actual head shared-third-corner faces',None
 if not (mobile[a]and (mobile[b] if stratum=='mobile/mobile'else not mobile[b])):return 'wrong immutable/mobile category',None
 if not all(np.abs(area(q,F[[a,b]]))>=1e-8)or not(3<=q[v,0]<=S-3 and 3<=q[v,1]<=S-3):return 'degenerate projected pair or frame boundary',None
 vis,delta,native_count=native_visibility(q,F,v)
 if not vis:return 'source full-context continuous ray not visible',{'delta_m':delta,'cover_count':native_count}
 return None,{'delta_m':delta,'cover_count':native_count}
def state_data(d,c,i):
 q=project(d,c,i);F=d[f'{i}F'];G=d[f'{i}G'];B=d[f'{i}B']
 assert np.isfinite(q).all()and np.isfinite(B).all()
 mobile=np.any(B!=0,axis=(0,2))[F].any(1)
 return q,F,G,mobile
def selection(d,cases):
 source_anchors=[];selection_receipts=[]
 for row in cases:
  i=row['view'];c=np.asarray(row['coeff'],float);q,F,G,mobile=state_data(d,c,i)
  if 'fixed' in row:
   v,a,b=row['fixed'];reason,s=qualify_fixed(q,F,G,mobile,v,a,b,row['stratum'])
   selected=None if reason else {'vertex':v,'pair':[a,b],'source_visibility':s}
   selection_receipts.append({**row,'source_roster_count':1,'source_checked':1,'selection':selected,'abstain_reason':reason,'actual_source_ray_receipt':s})
  else:
   roster,n=geometry_pair_roster(q,F,G,mobile,row['stratum']);checked=0;selected=None
   for score,v,a,b in roster[:40]:
    checked+=1;reason,s=qualify_fixed(q,F,G,mobile,v,a,b,row['stratum'])
    if reason is None:
     selected={'vertex':v,'pair':[a,b],'source_visibility':s,'projected_pair_min_area2_px':-score};break
   selection_receipts.append({**row,'source_roster_count':n,'source_checked':checked,'selection':selected,'abstain_reason':None if selected else 'no visible qualified among first 40 actual pair vertices'})
  if selected:
   vertex=selected['vertex'];p=q[vertex];x=int(np.floor(p[0]));y=int(np.floor(p[1]));cx=x+.5;cy=y+.5
   assert abs(cx-p[0])<=.5 and abs(cy-p[1])<=.5
   source_anchors.append({**row,**selected,'source_actual_projected_anchor':p.tolist(),'registered_pixel_xy':[x,y],'orthographic_pixel_translation_xy':[float(cx-p[0]),float(cy-p[1])]})
 return source_anchors,selection_receipts
def shift_projection(q,p,cx,cy):
 out=q.copy()
 out[:,0]=(q[:,0]-p[0])+cx
 out[:,1]=(q[:,1]-p[1])+cy
 return np.ascontiguousarray(out)
def face_target_superset(q,F,x,y,moving):
 # Exact integer-box rule of compiled raster, no triangle coverage guess.
 T=q[F[moving]]
 xlo=np.ceil(T[:,:,0].min(1)-.5);xhi=np.floor(T[:,:,0].max(1)-.5)
 ylo=np.ceil(T[:,:,1].min(1)-.5);yhi=np.floor(T[:,:,1].max(1)-.5)
 return moving[(xlo<=x)&(xhi>=x)&(ylo<=y)&(yhi>=y)].copy()
def actual_diagnostic(d,row):
 i=row['view'];c=np.asarray(row['coeff'],float);q,F,G,mobile=state_data(d,c,i)
 v=row['vertex'];a,b=row['pair'];x,y=row['registered_pixel_xy'];p=q[v]
 assert p.tolist()==row['source_actual_projected_anchor']
 qs=shift_projection(q,p,x+.5,y+.5)
 q0s=shift_projection(project(d,np.zeros(4),i),p,x+.5,y+.5)
 assert qs[v,0]==x+.5 and qs[v,1]==y+.5 and qs[v,2].tobytes()==p[2].tobytes()
 static_ids=np.flatnonzero(~mobile).astype(np.int32);moving=np.flatnonzero(mobile).astype(np.int32)
 iv=np.unique(F[static_ids]);assert bits(qs[iv],q0s[iv])
 # Independent original raster of the two real native face rows separately;
 # full actual source context evaluated in the second stage.
 pair=[]
 for k in (a,b):
  isolated=empty();ref(qs,np.ascontiguousarray(F[[k]]),np.ascontiguousarray(G[[k]]),isolated)
  z=payload_at(isolated,x,y);pair.append({'face':k,'mobile':bool(mobile[k]),'target':z})
 pair_exact=all(z['target']['original_face_id']==0 and z['target']['owner']==13 and z['target']['depth_hex']==p[2].tobytes().hex() for z in pair)
 baseline=empty();ref(qs,F,G,baseline)
 target0=payload_at(baseline,x,y);winner=target0['original_face_id']
 # Actual full-context target agrees with source anchor depth and real
 # incident native owner (allow a different raw index at exactly same vertex).
 incident=winner>=0 and (v in F[winner] or any(bits(qs[k],qs[v])for k in F[winner]))
 visible=bool(incident and target0['owner']==13 and target0['depth_m']is not None and abs(target0['depth_m']-p[2])<=1e-8)
 stage=empty();static_tie=indexed(q0s,F,G,static_ids,stage)
 out={};full=[]
 for label,ids in [('ascending',moving),('reversed',moving[::-1].copy())]:
  ar=tuple(z.copy()for z in stage);stats=indexed(qs,F,G,ids,ar);comp=array_comparison(baseline,ar)
  out[label]={'raw_bits':comp,'global_equal_depth_events':stats[0],'global_earlier_id_replacements':stats[1],'target':payload_at(ar,x,y)}
  full.append(ar)
 # Actual full static buffer and COMPLETE moving target AABB superset. Trace
 # unchanged indexed kernel one original mobile face at a time descending,
 # not a modified local synthetic mesh. Other pixels out of scope.
 trace=tuple(z.copy()for z in stage);target_static=payload_at(trace,x,y)
 target_ids=face_target_superset(qs,F,x,y,moving)[::-1].copy()
 assert len(target_ids)>0
 changes=[];witness=[]
 for k in target_ids:
  before=payload_at(trace,x,y)
  stats=indexed(qs,F,G,np.asarray([k],np.int32),trace)
  after=payload_at(trace,x,y)
  if before!=after:
   old=before['original_face_id'];new=after['original_face_id']
   changes.append({'actual_visited_source_face':int(k),'before':before,'after':after,'global_tie_stats_for_face':stats})
   if old>=0 and new==int(k)and new<old and before['depth_m']==after['depth_m']and before['depth_m'] is not None and abs(after['depth_m']-p[2])<=1e-8 and v in F[old]and v in F[new]:
    # Real earlier-ID change on a common actual material vertex and same
    # numerical depth; require matching native anchor depth bits in both.
    if before['depth_hex']==after['depth_hex']==p[2].tobytes().hex():
     witness.append({'old_original_face_id':old,'earlier_original_face_id':new,'old_mobile':bool(mobile[old]),'new_mobile':bool(mobile[new]),'category':'mobile/mobile' if mobile[old]else 'static/mobile','depth_hex':after['depth_hex'],'actual_anchor_depth_m':after['depth_m'],'target_pixel_xy':[x,y],'same_native_vertex':v})
 trace_target=payload_at(trace,x,y)
 trace_exact=trace_target==out['reversed']['target']
 return {**row,'pair_original_individual_depths':pair,'pair_exact_registered_anchor':pair_exact,'source_full_target':target0,
  'source_full_visible_anchor':visible,'winner_incident_actual_source_vertex':bool(incident),'source_depth_difference_m':None if target0['depth_m']is None else float(target0['depth_m']-p[2]),'original_full_hashes':{'depth':AH(baseline[0]),'original_face_id':AH(baseline[1]),'owner':AH(baseline[2])},
  'static_first_target':target_static,'static_tie_stats':static_tie,'comparisons':out,'static_vertex_bits_exact':True,
  'complete_target_bbox_moving_roster':target_ids.tolist(),'full_context_target_trace':changes,'trace_final_target':trace_target,'trace_target_exact_full_reversed':trace_exact,'actual_anchor_earlier_id_tie_witnesses':witness}
start=time.monotonic()
source_sha='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
assert H(R/'source.glb')==source_sha
assert H(R/'Q8-E1-STOP-HANDOFF.sha256')=='583ab3e8ace5f56cc70f2e664434b73319a9d172cfb28f4dad08433293488701'
assert H(R/'static-cache-qualification/SOURCE-CACHE-HANDOFF.sha256')=='a2c5df533b24f3a72dd9ab4f727c80afb2a3c39f94068b45579137dbc7e6d818'
assert not any((R/p).exists()for p in ('pure-A-calibration.json','B-ridge-model.npy','held-candidates.json','evaluation-private','candidate-output-freeze.json'))
payload=J(R/'inverse-input/pure-data.json');receipt=J(R/'inverse-input/cache-receipt.json')
assert H(R/'inverse-input/pure-data.json')==receipt['pure_data_sha256']and H(R/'inverse-input/native-decoder-73.npz')==receipt['decoder_cache_sha256']
with np.load(R/'inverse-input/native-decoder-73.npz',allow_pickle=False)as nz:
 d={k:np.ascontiguousarray(nz[k])if nz[k].ndim else nz[k]for k in nz.files}
REF=ct.CDLL(str(R/'owner_raster.so')).owner_raster
REF.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p];REF.restype=None
IDX=ct.CDLL(str(R/'static-cache-qualification/indexed_owner_raster.so')).indexed_owner_raster
IDX.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p];IDX.restype=None
neutral=[a for a in payload['rows']if a['pure_clip']=='neutral']
joy=[a for a in payload['rows']if a['pure_clip']=='Joyful smile'and a['author_coeff']==[1,0,0,0]]
assert len(neutral)==len(joy)==1 and neutral[0]['author_coeff']==[0,0,0,0]
cases=[{'case':'independent-QA-fixed-real-crop','state':'neutral','coeff':neutral[0]['author_coeff'],'view':2,'stratum':'mobile/mobile','fixed':[7063,17000,17022]}]
# Exactly three other source-state/view settings, each two disjoint strata.
for state,c,i in [('neutral',neutral[0]['author_coeff'],0),('neutral',neutral[0]['author_coeff'],1),('Joy original pure peak',joy[0]['author_coeff'],0)]:
 for st in ('mobile/mobile','static/mobile'):
  cases.append({'case':f'{state}-view{i}-{st}','state':state,'coeff':c,'view':i,'stratum':st})
anchors,sel=selection(d,cases)
assert len(anchors)<=7 and len(sel)==7
write(D/'selected-anchors.json',{'scope':'Actual source topology/continuous visibility selection before any diagnostic raster or tie outcome. No alternate after evaluation.','source_sha256':source_sha,'all_source_selection_receipts':sel,'fixed_selected_anchors':anchors})
print('source anchors selected',len(anchors),'of 7',H(D/'selected-anchors.json'),flush=True)
result=[]
with (D/'native-tie-witnesses.jsonl').open('x',buffering=1)as log:
 for row in anchors:
  a=actual_diagnostic(d,row);result.append(a);log.write(json.dumps(a,allow_nan=False)+'\n');log.flush()
  print(row['case'],'visible',a['source_full_visible_anchor'],'earlier anchor',len(a['actual_anchor_earlier_id_tie_witnesses']),'raw',a['comparisons'],flush=True)
  # Fail closed on any genuine raw/trace discrepancy. No later alternate or rerun.
  assert all(all(v['raw_bits'].values())for v in a['comparisons'].values())and a['trace_target_exact_full_reversed'],'Exact native full/trace parity failed'
w=[x for r in result for x in r['actual_anchor_earlier_id_tie_witnesses']]
live=[r for r in result if r['source_full_visible_anchor']and r['pair_exact_registered_anchor']]
gates={'actual_source_anchor_selected_and_full_context_visible':bool(result)and all(r['source_full_visible_anchor']for r in result),
 'isolated_real_source_pairs_exact_registered_vertex_depth':bool(result)and all(r['pair_exact_registered_anchor']for r in result),
 'all_selected_full_raw_depth_face_owner_bits_both_orderings':bool(result)and all(all(all(v['raw_bits'].values())for v in r['comparisons'].values())for r in result),
 'all_selected_target_trace_matches_full_reversed':bool(result)and all(r['trace_target_exact_full_reversed']for r in result),
 'real_visible_anchor_earlier_original_ID_equal_depth_witness':any(r['actual_anchor_earlier_id_tie_witnesses']for r in live),
 'source_actual_bytes_unchanged':H(R/'source.glb')==source_sha}
assert not any((R/p).exists()for p in ('pure-A-calibration.json','B-ridge-model.npy','held-candidates.json','evaluation-private','candidate-output-freeze.json'))
out={'scope':'Actual source-known diagnostic camera translation at original real shared triangle vertex, not original 41 measurements, fitted geometry, held or synthetic target. Tie qualification only.','source_sha256':source_sha,'selected_anchors_sha256':H(D/'selected-anchors.json'),'actual_witness_rows_sha256':H(D/'native-tie-witnesses.jsonl'),'source_cases_predeclared':7,'source_selected_actual':len(anchors),'actual_diagnostic_complete':len(result),'actual_visible_pair_exact':len(live),'actual_earlier_anchor_tie_witness_count':len(w),'actual_mobile_mobile_earlier_anchor_witnesses':sum(a['category']=='mobile/mobile'for a in w),'actual_static_mobile_earlier_anchor_witnesses':sum(a['category']=='static/mobile'for a in w),'gates':gates,'qualified':all(gates.values()),'wall_s':time.monotonic()-start,'no_A_no_B_no_held_no_candidate':True}
write(D/'qualification-result.json',out);print(json.dumps(out,indent=2),flush=True)
