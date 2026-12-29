"""Actual original Run source endpoint and neighboring keys only; no candidate."""
from pathlib import Path
import json,sys,time
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
S=C/'dist/pilot/anime-pilot-quad.glb';m=PosedGLB(S);node,k,name,p=next(x for x in m.surfaces()if x[2]=='Legs/0');at=p['attributes'];P=m.array(at['POSITION']);F=m.triangles(name,p);_,first,ix=np.unique(P,axis=0,return_index=True,return_inverse=True)
skin=m.doc['skins'][m.nodes[node]['skin']];J=m.array(at['JOINTS_0']).astype(int);W=m.array(at['WEIGHTS_0']);D0=np.zeros((len(P),len(skin['joints'])))
for j in range(J.shape[1]):np.add.at(D0,(np.arange(len(P)),J[:,j]),W[:,j])
D0/=D0.sum(1,keepdims=True);assert np.array_equal(D0,D0[first[ix]])
names={x['name']:i for i,x in enumerate(m.nodes)if 'name'in x};targets=[names[n]for n in ['thigh_r','calf_r','foot_r','ball_r']];desc=set(targets);todo=list(targets)
while todo:
 n=todo.pop()
 for k in m.nodes[n].get('children',[]):
  if k not in desc:desc.add(k);todo.append(k)
affected=(np.isin(np.array(skin['joints'])[J],list(desc))&(W>0)).any(1);selected=affected[F].any(1);assert np.array_equal(affected,affected[first[ix]])
I=ix[F];deg=(np.diff(np.sort(I,axis=1),axis=1)==0).any(1);ts=m.clip_keys('Run_Loop')
np.savez_compressed(D/'private-source-leg-domain.npz',I=I,first=first,ix=ix,selected=selected,affected=affected,original_times=ts)
def proper(m,t):
 parts=m.parts(clip='Run_Loop',time=t);leg=next(x for x in parts if x.name=='Legs/0');Q=leg.points[first];dup=float(np.max(np.linalg.norm(leg.points-Q[ix],axis=1))*1000);assert dup<1e-6
 # Original face ordering kept, exact bind-weld duplicate positions/skin provenance.
 v=Q[I[selected]].reshape(-1,3);lo=v.min(0);hi=v.max(0);ret={'Legs_self_or_complement':exact(Q,I,selected).tolist()};tested=[];skip=[]
 for x in parts:
  if x is leg:continue
  if (x.points.max(0)<lo).any()or(x.points.min(0)>hi).any():skip.append(x.name);continue
  q=x.points[x.triangles];keep=((q.min(1)<=hi)&(q.max(1)>=lo)).all(1)
  if not keep.any():skip.append(x.name);continue
  # Select only actual affected triangles; compare all geometry in overlapping AABB context.
  pairs=cross_exact(Q,I,x.points,x.triangles,selected_a=selected,selected_b=keep)
  ret[x.name]=pairs.tolist();tested.append({'owner':x.name,'triangles':int(keep.sum())})
 return ret,{'duplicate_world_max_mm':dup,'complete_original_other_owners':len(parts)-1,'bbox_disjoint':skip,'broadphase_tested':tested,'actual_proper_counts':{k:len(v)for k,v in ret.items()}}
rows=[];ids=[];begin=time.monotonic()
for label,t in [('start',float(ts[0])),('first_original_key',float(ts[1])),('penultimate_original_key',float(ts[-2]))]:
 st=time.monotonic();p,r=proper(m,t);rows.append({'label':label,'actual_source_time':t,'seconds':time.monotonic()-st,**r});ids.append({'label':label,'pairs':p});print(label,r,'elapsed',time.monotonic()-st,flush=True)
 if time.monotonic()-begin>90:break
res={'scope':'Original Pilot actual native Run_Loop, right leg affected faces from explicit four native bone channels and descendants; all34 actual owners as context. Exact source endpoint and adjacent original keys only, no candidate or held midpoints. Original source proper crossing excludes shared physical index and tangency/coplanarity.','native_affected_raw_rows':int(affected.sum()),'native_affected_welded_rows':int(affected[first].sum()),'native_affected_triangle_rows':int(selected.sum()),'full_leg_T':len(F),'full_leg_exact_welded_V':len(first),'original_welded_degenerate_T':int(deg.sum()),'affected_original_welded_degenerate_T':int((deg&selected).sum()),'all_welded_duplicate_weights_exact':True,'target_node_ids':targets,'descendant_node_ids':sorted(desc),'rows':rows,'elapsed_s':time.monotonic()-begin}
(D/'source-contact-qualification.json').write_text(json.dumps(res,indent=2)+'\n');(D/'private-source-contact-ids.json').write_text(json.dumps(ids,separators=(',',':'))+'\n')
