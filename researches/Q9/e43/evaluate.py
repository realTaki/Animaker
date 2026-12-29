"""Actual original/equal native P mapping and exact source-relative posed triangle IDs."""
from pathlib import Path
import sys,json,hashlib,time,base64
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
s=np.load(D/'private-source-geometry.npz');q=np.load(D/'private-source-owner-seeds.npz');P=s['P'];I=s['I'];r2p=s['raw_to_phys'];ridx=s['source_rawIDs'];fi=s['source_faceIDs'];rim=s['rim'];E=q['E'];first=np.zeros(len(P),int);first[r2p]=np.arange(len(ridx));rimraw=np.flatnonzero(np.isin(r2p,rim));source=C/'dist/pilot/anime-pilot-quad.glb';g=PosedGLB(source);models={'T':g,'A':PosedGLB(D/'private-A.glb'),'B':PosedGLB(D/'private-B.glb')}
roster=json.loads((D/'actual-fresh-source-pose-roster.json').read_text());src_contact=json.loads((D/'private-source-pose-contact-identities.json').read_text());assert len(roster)==len(src_contact)==13
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
jn=g.doc['skins'][g.nodes[190]['skin']]['joints'];by={g.nodes[n]['name']:i for i,n in enumerate(jn)}
def src_at(m):return m.doc['meshes'][m.nodes[190]['mesh']]['primitives'][0]['attributes']
def W(m):
 a=src_at(m);jj=m.array(a['JOINTS_0'])[ridx[first]].astype(int);ww=m.array(a['WEIGHTS_0'])[ridx[first]];v=np.zeros((len(P),len(jn)))
 for k in range(jj.shape[1]):np.add.at(v,(np.arange(len(P)),jj[:,k]),ww[:,k])
 return v/v.sum(1,keepdims=True)
sw=W(g);weights={}
for arm in 'AB':
 mm=models[arm];a=src_at(mm);j0=mm.array(a['JOINTS_0'])[ridx];w0=mm.array(a['WEIGHTS_0'])[ridx];v=W(mm)
 ee=np.abs(v-sw).sum(1);weights[arm]={'L1_mean_all_physical_rows':float(ee.mean()),'L1_p95':float(np.quantile(ee,.95)),'L1_max':float(ee.max()),'mean_by_geom_owner':{str(z):float(ee[np.argmin(q['axis_owner_distance'],axis=1)==k].mean())for k,z in enumerate(q['names'])},'max_nonnegative_slot_sum_error':float(abs(w0.sum(1)-1).max()),'has_negative_weight':bool((w0<0).any()),'max_positive_slots':int((w0>0).sum(1).max())}
 assert weights[arm]['max_nonnegative_slot_sum_error']<1e-6 and not weights[arm]['has_negative_weight'] and weights[arm]['max_positive_slots']<=4
print('actual evaluator-only original W discrepancies:',weights,flush=True)
def proper(Q,parts):
 p=parts['Torso/0'];coat=parts['Coat/0'];selfp=exact(Q,I,np.ones(len(I),bool));lo=Q.min(0);hi=Q.max(0)
 ret={'hand_self':fi[selfp].tolist()}
 for name,other in [('TorsoContext',p),('CoatContext',coat)]:
  t=other.points[other.triangles];bound=((t.max(1)>=lo)&(t.min(1)<=hi)).all(1)
  if name=='TorsoContext':bound[fi]=False
  if bound.any():
   x=cross_exact(Q,I,other.points,other.triangles,selected_b=bound);ret[name]=np.c_[fi[x[:,0]],x[:,1]].tolist()
  else:ret[name]=[]
 return ret
def shape(Q,S):
 e=np.linalg.norm(Q-S,axis=1)*1000
 d=np.cross(Q[I[:,1]]-Q[I[:,0]],Q[I[:,2]]-Q[I[:,0]]);t=np.cross(S[I[:,1]]-S[I[:,0]],S[I[:,2]]-S[I[:,0]])
 da=np.linalg.norm(d,axis=1);ta=np.linalg.norm(t,axis=1);v=np.clip(np.einsum('ij,ij->i',d,t)/np.maximum(da*ta,1e-30),-1,1)
 ed=np.linalg.norm(Q[E[:,0]]-Q[E[:,1]],axis=1);et=np.linalg.norm(S[E[:,0]]-S[E[:,1]],axis=1)
 return {'RMS_mm':float(np.sqrt((e**2).mean())),'p95_mm':float(np.quantile(e,.95)),'max_mm':float(e.max()),'face_normal_difference_p95_deg':float(np.quantile(np.degrees(np.arccos(v)),.95)),'edge_relative_length_difference_p95':float(np.quantile(abs(ed-et)/np.maximum(et,1e-12),.95)),'degenerate_source_or_candidate':int(np.count_nonzero((da<=1e-16)|(ta<=1e-16)))}
def setpairs(xs):return set(tuple(a)for a in xs)
outside=np.flatnonzero(~np.isin(np.arange(26579),ridx));controls=outside[np.linspace(0,len(outside)-1,128,dtype=int)]
read_ids=np.r_[ridx,controls];ref={a:[]for a in models};rec=[];private_ids=[];cameras=[]
ub=s['palm']-s['wrist'];ub/=np.linalg.norm(ub);vb=s['segments'][12,0]-s['wrist'];vb-=ub*(vb@ub);vb/=np.linalg.norm(vb);db=np.cross(ub,vb);db/=np.linalg.norm(db)
t0=time.monotonic()
for k,r in enumerate(roster):
 parts={a:{p.name:p for p in mm.parts(only=('Torso/0','Coat/0'),clip=r['clip'],time=r['time_s'])}for a,mm in models.items()}
 st={**r,'original_source_pair_counts':{k:len(v)for k,v in src_contact[k].items()},'arms':{}}
 base=parts['T']['Torso/0'].points;QP=base[ridx[first]]
 for arm in models:
  z=parts[arm]['Torso/0'].points;P0=z[ridx[first]];ref[arm].append(np.ascontiguousarray(z[read_ids],dtype='<f4'))
  if arm=='T':continue
  outside_delta=float(np.max(np.linalg.norm(z[outside]-base[outside],axis=1))*1000);coated=float(np.max(np.linalg.norm(parts[arm]['Coat/0'].points-parts['T']['Coat/0'].points,axis=1))*1000);boundary_delta=float(np.max(np.linalg.norm(z[ridx[rimraw]]-base[ridx[rimraw]],axis=1))*1000);duplicate=float(np.max(np.linalg.norm(z[ridx]-P0[r2p],axis=1))*1000)
  pp=proper(P0,parts[arm]);private_ids.append((k,arm,pp))
  st['arms'][arm]={**shape(P0,QP),'unmodified_Torso_max_mm':outside_delta,'original_Coat_max_mm':coated,'actual_cuff_posed_max_mm':boundary_delta,'physical_duplicate_max_mm':duplicate,
  'raw_pair_counts':{c:len(v)for c,v in pp.items()},'novel_pair_counts_vs_source':{c:len(setpairs(v)-setpairs(src_contact[k][c]))for c,v in pp.items()},'removed_original_pairs':{c:len(setpairs(src_contact[k][c])-setpairs(v))for c,v in pp.items()}}
 rec.append(st)
 # Native per-state camera only (original source geometry and bone frame, does not fit);
 # same original source center, fixed two orthographic views and .27m span for every arm.
 world=g.world(moved=g._at_time(r['clip'],r['time_s']) if r['clip']else {})
 skin=g.doc['skins'][g.nodes[190]['skin']];h=by['hand_r'];ib=g.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)[h];K=world[jn[h]]@ib
 v=K[:3,:3]@ub;v/=np.linalg.norm(v);d=K[:3,:3]@db;d-=v*np.dot(v,d);d/=np.linalg.norm(d);b=np.cross(v,d);b/=np.linalg.norm(b);center=(QP.min(0)+QP.max(0))/2
 cameras.append({'label':r['name'],'clip':r['clip'],'time':r['time_s'],'center':center.tolist(),'up':v.tolist(),'directions':[d.tolist(),b.tolist()],'span':.27})
 print(r['name'],[(a,st['arms'][a]['RMS_mm'],st['arms'][a]['novel_pair_counts_vs_source'])for a in 'AB'],flush=True)
out={'scope':'actual original author W and real source native poses evaluator only; proper contact selected hand/self and all actual unchanged Torso+Coat bbox-conservative; exclude unrelated props/body owners; source original inherited retained, not collision-free','original_weights_evaluator_only':weights,'rows':rec,'elapsed_s':time.monotonic()-t0}
arms={}
for a in 'AB':
 rows=[r['arms'][a]for r in rec];held=rows[1:]
 mean=float(np.sqrt(np.mean([r['RMS_mm']**2for r in held])));mx=max(r['max_mm']for r in rows)
 gates={'G1_source_geometry_and_fixed_cuff':all(r['unmodified_Torso_max_mm']==r['original_Coat_max_mm']==r['actual_cuff_posed_max_mm']==r['physical_duplicate_max_mm']==0 for r in rows),'G2_finite_normalized_4_slots':weights[a]['max_nonnegative_slot_sum_error']<1e-6 and not weights[a]['has_negative_weight'] and weights[a]['max_positive_slots']<=4,'G3_source_held_pose_RMS_and_max':mean<=2 and mx<=10,'G4_no_novel_proper_source_pairs':all(sum(r['novel_pair_counts_vs_source'].values())==0 for r in rows)}
 arms[a]={'all_held_RMS_mm':mean,'max_all_actual_source_delta_mm':mx,'gates_pre_native':gates,'all_novel_source_pair_occurrences':sum(sum(r['novel_pair_counts_vs_source'].values())for r in rows)}
A,B=arms['A'],arms['B'];comparative={'C1_W_L1_mean_B_at_most_.90_A':weights['B']['L1_mean_all_physical_rows']<=.9*weights['A']['L1_mean_all_physical_rows'],'C2_pooled_held_RMS_B_at_most_.90_A_and_gain_.20mm':B['all_held_RMS_mm']<=.9*A['all_held_RMS_mm'] and A['all_held_RMS_mm']-B['all_held_RMS_mm']>=.20,'C3_each_actual_phase_RMS_B_at_most_A_plus_.20mm':all(r['arms']['B']['RMS_mm']<=r['arms']['A']['RMS_mm']+.20 for r in rec[1:])}
out['arms']=arms;out['comparison']=comparative
(D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-actual-source-relative-pairs.json').write_text(json.dumps(private_ids,separators=(',',':'))+'\n')
np.savez_compressed(D/'private-native-stock-read.npz',ids=read_ids,**{a:np.asarray(x)for a,x in ref.items()});(D/'stock-camera.json').write_text(json.dumps(cameras,indent=2)+'\n')
print(arms,comparative,'time',out['elapsed_s'])
