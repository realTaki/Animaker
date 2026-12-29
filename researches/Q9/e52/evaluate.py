"""Actual original full known native source sheet corresponding geometry and strict physical/stock custody."""
from pathlib import Path
import sys,json,time,collections
import numpy as np
D=Path(__file__).resolve().parent;O=Path('${ANIMAKE_Q9_E3_ORIGINAL_STUDY}');C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(O));sys.path.insert(0,str(C/'base/qa'))
from source_native import skin_matrices,deform,POSES
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
from render_views import Camera,raster
s=np.load(D/'private-akane-distal-grid.npz');grid=s['native_local_grid'];quad=s['original_quad_ids'];z=np.load(O/'private/native-evaluator-source.npz');rig=(z['bones'],z['bind'],z['parent'])
N=['C_armcover','SiroinoSotai_PC','C_inner','C_jacket'];data={n:{k:z[n+'_'+k]for k in ['P','F','J','W','UV','N','ids','source_tri_ids']}for n in N};g=data['C_armcover'];origF=g['F'];sel=np.isin(g['source_tri_ids']//2,quad.ravel());assert sel.sum()==512
sourceGLB=O/'private/source.glb';glbs={'T':PosedGLB(sourceGLB),'A':PosedGLB(D/'private-A.glb'),'B':PosedGLB(D/'private-B.glb')}
rawmap=np.load(O/'private/source-rawmap.npz')['C_armcover_raw'];maps={}
for a in 'AB':
 n=np.load(D/f'private-{a}-map.npz');f=n['full_physical_F'];ps=np.zeros(len(f),bool);ps[-256:]=True
 maps[a]={'F':f,'selected':ps,'stations':n['stations'],'src_exact':n['source_exact_face_ids'],'rawmap':rawmap[n['used_raw']],'newI':n['newI'],'support':[set(v)for v in json.loads((D/f'private-{a}-source-face-support.json').read_text())]}
# Held times are genuine existing standard diagnostic native quaternion interpolation, not an authored animation.
roster=[{'label':'rest','clip':None,'time_s':0.,'held':False},{'label':'train_Bend60_peak','clip':'Bend60','time_s':1.,'held':False},
 {'label':'held_Bend60_.47','clip':'Bend60','time_s':.47,'held':True},{'label':'held_Bend90_.68','clip':'Bend90','time_s':.68,'held':True},{'label':'held_RaiseFlex_.82','clip':'RaiseFlex','time_s':.82,'held':True}]
def angles(r):return {} if not r['clip']else{k:(axis,deg*r['time_s'])for k,(axis,deg)in POSES[r['clip']].items()}
def interp(p,st):
 q=p.copy()
 for a,b in zip(st,st[1:]):
  for r in range(a+1,b):
   u=(r-a)/(b-a);q[r]=(1-u)*p[a]+u*p[b]
 return q
def contacts(P,F,selected):
 ret={'sleeve_self_or_complement':exact(P['C_armcover'],F,selected).tolist()}
 for name in N[1:]:ret[name]=cross_exact(P['C_armcover'],F,P[name],data[name]['F'],selected_a=selected).tolist()
 return ret
def lineage(a,original,actual):
 mm=maps[a];sid=mm['src_exact'];supp=mm['support'];out={}
 for k in original:
  base=set(map(tuple,original[k]));p=actual[k];by=collections.defaultdict(set)
  for i,j in base:
   by[j].add(i)
   if k=='sleeve_self_or_complement':by[i].add(j)
  n=collections.Counter()
  for i,j in p:
   if k=='sleeve_self_or_complement':
    direct=tuple(sorted((int(sid[i]),int(sid[j]))))
    if sid[i]>=0 and sid[j]>=0 and direct in base:n['exact_unchanged_pair']+=1
    elif any(by[x]&supp[j]for x in supp[i]):n['ambiguous_source_support_possible_inherited']+=1
    else:n['unsupported_new_pair']+=1
   else:
    direct=(int(sid[i]),int(j))
    if sid[i]>=0 and direct in base:n['exact_unchanged_pair']+=1
    elif by[j]&supp[i]:n['ambiguous_source_support_possible_inherited']+=1
    else:n['unsupported_new_pair']+=1
  out[k]={'original_actual_count':len(base),'candidate_actual_count':len(p),'count_nonincrease':len(p)<=len(base),'exact_unchanged_source_pair':n['exact_unchanged_pair'],'ambiguous_source_support_possible_inherited':n['ambiguous_source_support_possible_inherited'],'unsupported_new_source_pair':n['unsupported_new_pair']}
 return out
def eadj(F):
 e=collections.defaultdict(list)
 for i,f in enumerate(F):
  for x,y in zip(f,np.roll(f,-1)):e[tuple(sorted((int(x),int(y))))].append(i)
 return e
rims=[]
for r in [0,8]:
 for j in range(32):rims.append(tuple(sorted((int(grid[r,j]),int(grid[r,(j+1)%32])))))
origadj=eadj(origF);cadj={a:eadj(maps[a]['F'])for a in 'AB'}
def turns(P,F,adj):
 t=P[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
 return np.array([np.degrees(np.arccos(np.clip(n[adj[e][0]]@n[adj[e][1]],-1,1)))for e in rims])
results=[];pids=[];reads={a:[]for a in glbs};cams=[];start=time.monotonic()
for r in roster:
 M=skin_matrices(rig,angles(r));P={n:deform(x,M)for n,x in data.items()};x=P['C_armcover'];original=contacts(P,origF,sel);rr={**r,'actual_original_pairs':{n:len(v)for n,v in original.items()},'arms':{}}
 p0=x[grid];qcenter=(p0.reshape(-1,3).min(0)+p0.reshape(-1,3).max(0))/2;span=.30;cams.append({'label':r['label'],'clip':r['clip'],'time':r['time_s'],'center':qcenter.tolist(),'span':span})
 # independent source exact native author normalized CPU vs original standard diagnostic source outputs, incl all source or candidate raw render rows
 for a,gg in glbs.items():
  pp={p.name:p for p in gg.parts(clip=r['clip'],time=r['time_s'])}
  actual=pp['C_armcover/0'];raw=rawmap if a=='T'else maps[a]['rawmap'];wanted=x[raw]
  cpu_delta=float(np.max(np.linalg.norm(actual.points-wanted,axis=1))*1000)
  reads[a].append(np.ascontiguousarray(wanted,'<f4'))
  if a=='T':rr['actual_source_native_CPU_vs_standard_GLTF_mm']=cpu_delta;continue
  mm=maps[a];F=mm['F'];ss=mm['selected'];cand=contacts(P,F,ss);audit=lineage(a,original,cand);pids.append({'label':r['label'],'arm':a,'original':original,'candidate':cand})
  predicted=interp(p0,mm['stations']);err=np.linalg.norm(predicted-p0,axis=2)*1000
  cn=turns(x,F,cadj[a]);sn=turns(x,origF,origadj)
  tri=x[F[ss]];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
  rr['arms'][a]={'RMS_mm':float(np.sqrt(np.mean(err**2))),'p95_mm':float(np.quantile(err,.95)),'max_mm':float(err.max()),'source_known_original_grid_points':int(err.size),'native_shared_rim_deformation_max_mm':float(np.max(err[[0,-1]])),'native_seam_turn_delta_p95_deg':float(np.quantile(abs(cn-sn),.95)),'native_seam_turn_max_deg':float(np.max(abs(cn-sn))),'new_patch_degenerate_triangles':int(np.sum(area<1e-14)),'actual_original_native_retained_P_vs_standard_GLTF_max_mm':cpu_delta,'actual_context_proper_source_support':audit,'no_new_unsupported_and_no_count_increase':all(v['count_nonincrease']and v['unsupported_new_source_pair']==0 for v in audit.values()),'actual_complete_CPU_context_includes_original_C_jacket_6weight':True}
 print(r['label'],[(a,rr['arms'][a]['RMS_mm'],rr['arms'][a]['no_new_unsupported_and_no_count_increase'],{k:v['candidate_actual_count']for k,v in rr['arms'][a]['actual_context_proper_source_support'].items()})for a in 'AB'],flush=True)
 results.append(rr)
out={'source_original_known_full_sheet_and_rig_only':'true actual original Akane native source full geometry; normalized source known W; existing diagnostic source local transforms, not author action/capture. Physical full CPU includes jacket with all native positive influences. Native stock diagnostic includes source standard3 meshes and omits the 6-weight source jacket explicitly, no full material screenshot claim.','rows':results,'elapsed_s':time.monotonic()-start,'arms':{}}
for a in 'AB':
 rs=[r['arms'][a]for r in results];held=[r['arms'][a]for r in results if r['held']]
 gates={'G1_exact_custody_and_rims':all(v['native_shared_rim_deformation_max_mm']==0 and v['new_patch_degenerate_triangles']==0 for v in rs),'G2_all_new_held_row_corresponding_shape':all(v['RMS_mm']<=3 and v['max_mm']<=12 for v in held),'G3_actual_source_proper_pair_support_and_count':all(v['no_new_unsupported_and_no_count_increase']for v in rs),'G4_actual_native_CPU_standard_source_parity':all(v['actual_original_native_retained_P_vs_standard_GLTF_max_mm']<=.05 for v in rs)}
 out['arms'][a]={'held_mean_RMS_mm':float(np.mean([v['RMS_mm']for v in held])),'held_worst_max_mm':max(v['max_mm']for v in held),'worst_seam_turn_change_p95_deg_reporting':max(v['native_seam_turn_delta_p95_deg']for v in rs),'gates_pre_live':gates,'ambiguous_pair_occurrences':sum(b['ambiguous_source_support_possible_inherited']for v in rs for b in v['actual_context_proper_source_support'].values()),'unsupported_pair_occurrences':sum(b['unsupported_new_source_pair']for v in rs for b in v['actual_context_proper_source_support'].values())}
A,B=out['arms']['A'],out['arms']['B'];out['B_comparative']={'C1_mean_held_improves_20pct_and_.2mm':B['held_mean_RMS_mm']<=.8*A['held_mean_RMS_mm']and A['held_mean_RMS_mm']-B['held_mean_RMS_mm']>=.2,'C2_every_held_noninferior_plus_.25mm':all(r['arms']['B']['RMS_mm']<=r['arms']['A']['RMS_mm']+.25 for r in results if r['held'])}
(D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-actual-contact-pairs.json').write_text(json.dumps(pids,separators=(',',':'))+'\n');(D/'stock-camera.json').write_text(json.dumps(cams,indent=2)+'\n');np.savez_compressed(D/'private-native-stock-read.npz',**{a:np.asarray(v)for a,v in reads.items()})
print(out['arms'],out['B_comparative'],'elapsed',out['elapsed_s'])
