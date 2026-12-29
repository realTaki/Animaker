"""Source-only exact equivalent batched preflight; no candidate or held times."""
from pathlib import Path
import json,sys,time,hashlib,signal
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import candidates,exact,cross_exact
from importlib import import_module
gate=import_module('equivalent-batched-crossing')
src=np.load(D/'private-source-leg-domain.npz');I=src['I'];first=src['first'];ix=src['ix'];selected=src['selected'];affected=src['affected'];ts=src['original_times']
m=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb')
def context(parts):
 leg=next(x for x in parts if x.name=='Legs/0');Q=leg.points[first];dup=float(np.max(np.linalg.norm(leg.points-Q[ix],axis=1))*1000);assert dup<1e-6
 v=Q[I[selected]].reshape(-1,3);lo=v.min(0);hi=v.max(0);tests=[];skip=[]
 for x in parts:
  if x is leg:continue
  if (x.points.max(0)<lo).any()or(x.points.min(0)>hi).any():skip.append(x.name);continue
  q=x.points[x.triangles];keep=((q.min(1)<=hi)&(q.max(1)>=lo)).all(1)
  if not keep.any():skip.append(x.name);continue
  tests.append((x,keep))
 return Q,dup,tests,skip
set0=np.flatnonzero(selected);subset=np.zeros(len(I),bool);subset[set0[np.linspace(0,len(set0)-1,512,dtype=int)]]=True
parts=m.parts(clip='Run_Loop',time=float(ts[0]));Q,dup,tests,skip=context(parts)
# Original same actual source subset candidate broadphase AND proper pair parity.
# Includes original full intra-sleeve and every possibly overlapping source context owner.
start=time.monotonic();s0=time.monotonic();cp0=candidates(Q,I,subset);p0=exact(Q,I,subset);old=time.monotonic()-s0
s1=time.monotonic();cp1=gate.collect(Q,I,subset);p1=gate.exact_batch(Q,I,subset);new=time.monotonic()-s1
assert np.array_equal(cp0,cp1)and np.array_equal(p0,p1)
print('actual parity self candidates/proper',len(cp0),len(p0),'base sec',old,'batch sec',new,flush=True)
parity={'actual_original_selected_subset_size':int(subset.sum()),'actual_full_source_T':len(I),'self':{'candidate_pairs':len(cp0),'proper_pairs':len(p0),'exact_pair_arrays':True,'base_s':old,'batch_s':new},'cross':{}}
for x,keep in tests:
 ia=np.flatnonzero(subset);ib=np.flatnonzero(keep);cut=len(ia);F0=np.vstack((I[ia],x.triangles[ib]+len(Q)));sel2=np.arange(len(F0))<cut;allP=np.vstack((Q,x.points))
 s0=time.monotonic();base=candidates(allP,F0,sel2);base=base[(base[:,0]<cut)&(base[:,1]>=cut)];base=np.column_stack((ia[base[:,0]],ib[base[:,1]-cut]));p0=cross_exact(Q,I,x.points,x.triangles,selected_a=subset,selected_b=keep);old=time.monotonic()-s0
 s1=time.monotonic();cp1=gate.collect(Q,I,subset,x.points,x.triangles,keep);p1=gate.cross_batch(Q,I,x.points,x.triangles,selected_a=subset,selected_b=keep);new=time.monotonic()-s1
 assert np.array_equal(base,cp1)and np.array_equal(p0,p1)
 parity['cross'][x.name]={'other_kept_T':int(keep.sum()),'candidate_pairs':len(base),'proper_pairs':len(p0),'exact_pair_arrays':True,'base_s':old,'batch_s':new};print('actual parity cross',x.name,len(base),len(p0),'seconds',old,new,flush=True)
parity['elapsed_s']=time.monotonic()-start
(D/'source-equivalence-subset-parity.json').write_text(json.dumps(parity,indent=2)+'\n')
def save(rows,ids):
 (D/'source-contact-batched-qualification.json').write_text(json.dumps({'scope':'Exact actual native Run_Loop selected right leg source endpoint and immediate neighboring original keys; original base subset parity exact, equivalent KD radius-binned candidate predicate + original strict penetrating; all34 actual owners broadphase, no candidate or held.','rows':rows,'elapsed_s':time.monotonic()-begin},indent=2)+'\n')
 (D/'private-batch-source-contact-ids.json').write_text(json.dumps(ids,separators=(',',':'))+'\n')
begin=time.monotonic();rows=[];ids=[]
for label,t in [('start',float(ts[0])),('first_original_key',float(ts[1])),('penultimate_original_key',float(ts[-2]))]:
 st=time.monotonic();p=m.parts(clip='Run_Loop',time=t);Q,dup,tests,skip=context(p);rows0={'Legs_self_or_complement':gate.exact_batch(Q,I,selected).tolist()}
 for x,keep in tests:rows0[x.name]=gate.cross_batch(Q,I,x.points,x.triangles,selected_a=selected,selected_b=keep).tolist()
 rows.append({'label':label,'actual_source_time_s':t,'duplicate_world_max_mm':dup,'all_context_owners':len(p)-1,'bbox_disjoint':skip,'broadphase_tested':[{'owner':x.name,'triangles':int(k.sum())}for x,k in tests],'actual_proper_counts':{k:len(v)for k,v in rows0.items()},'seconds':time.monotonic()-st})
 ids.append({'label':label,'pairs':rows0});save(rows,ids);print(label,rows[-1]['actual_proper_counts'],'seconds',rows[-1]['seconds'],flush=True)
 if time.monotonic()-begin>90:break
