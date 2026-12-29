"""Actual source-only native lower-leg/cloth contact qualification; no transition candidate."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import candidates,exact,cross_exact
m=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');n,k,owner,p=next(x for x in m.surfaces()if x[2]=='Legs/0');at=p['attributes'];j=np.asarray(m.doc['skins'][m.nodes[n]['skin']]['joints']);J=m.array(at['JOINTS_0']).astype(int);W=m.array(at['WEIGHTS_0']);names={n.get('name'):i for i,n in enumerate(m.nodes)};desc={names['calf_l'],names['calf_r']};todo=list(desc)
while todo:
 n=todo.pop()
 for k in m.nodes[n].get('children',[]):
  if k not in desc:desc.add(k);todo.append(k)
d=np.load(D/'private-sole-domain.npz');I=d['I'];first=d['first'];ix=d['ix'];sel=(np.isin(j[J],list(desc))&(W>0)).any(1);assert np.array_equal(sel,sel[first[ix]]);F=m.triangles(owner,p);assert np.array_equal(ix[F],I);selected=sel[F].any(1)
np.savez_compressed(D/'private-lowerleg-domain.npz',I=I,first=first,ix=ix,affected=sel,selected=selected)
from physical import context,proper,gate
parts={p.name:p for p in m.parts(clip='Walk_Loop',time=.5*m.clip_length('Walk_Loop'))};Q,dup,tests,skip=context(parts)
ids=np.flatnonzero(selected);subset=np.zeros(len(I),bool);subset[ids[np.linspace(0,len(ids)-1,512,dtype=int)]]=True
st=time.monotonic();c0=candidates(Q,I,subset);p0=exact(Q,I,subset);t0=time.monotonic()-st;st=time.monotonic();c1=gate.collect(Q,I,subset);p1=gate.exact_batch(Q,I,subset);t1=time.monotonic()-st;assert np.array_equal(c0,c1)and np.array_equal(p0,p1)
par={'scope':'Fixed actual 512 source affected original faces, full source same physical self context native data, same actual original strict candidate + proper pair arrays','self':{'candidate_pairs':len(c0),'proper_pairs':len(p0),'base_s':t0,'batch_s':t1,'exact_arrays':True},'cross':{}}
for n,(x,keep)in tests.items():
 ia=np.flatnonzero(subset);ib=np.flatnonzero(keep);cut=len(ia);F0=np.vstack((I[ia],x.triangles[ib]+len(Q)));P0=np.vstack((Q,x.points))
 st=time.monotonic();p=candidates(P0,F0,np.arange(len(F0))<cut);p=p[(p[:,0]<cut)&(p[:,1]>=cut)];c0=np.column_stack((ia[p[:,0]],ib[p[:,1]-cut]));p0=cross_exact(Q,I,x.points,x.triangles,selected_a=subset,selected_b=keep);t0=time.monotonic()-st
 st=time.monotonic();c1=gate.collect(Q,I,subset,x.points,x.triangles,keep);p1=gate.cross_batch(Q,I,x.points,x.triangles,selected_a=subset,selected_b=keep);t1=time.monotonic()-st;assert np.array_equal(c0,c1)and np.array_equal(p0,p1)
 par['cross'][n]={'candidate_pairs':len(c0),'proper_pairs':len(p0),'base_s':t0,'batch_s':t1,'exact_arrays':True}
(D/'source-equivalent-parity.json').write_text(json.dumps(par,indent=2)+'\n');print(par,flush=True)
rows=[];private=[]
for c in ['Walk_Loop','Run_Loop']:
 st=time.monotonic();t=.5*m.clip_length(c);parts={x.name:x for x in m.parts(clip=c,time=float(t))};r,info=proper(parts);rows.append({'source_clip':c,'source_dev_phase':.5,'source_native_time':t,'seconds':time.monotonic()-st,**info});private.append({'source_clip':c,'pairs':{k:v.tolist()for k,v in r.items()}});print(rows[-1],flush=True)
(D/'source-contact-qualification.json').write_text(json.dumps({'scope':'Actual source native both lower-leg (calf+descendant joints), all source Leg self/complement and all34 native other context by actual bbox. Source-only original Walk/Run development phase .5, not whole-scene contact safety.','selected_source_nodes':sorted(desc),'actual_native_raw_V':int(sel.sum()),'actual_welded_affected_V':int(sel[first].sum()),'actual_original_selected_T':int(selected.sum()),'original_full_T':len(I),'actual_source_inherited_selected_bind_degenerate_faces':int(((np.diff(np.sort(I,axis=1),axis=1)==0).any(1)&selected).sum()),'rows':rows},indent=2)+'\n');(D/'private-source-contact-ids.json').write_text(json.dumps(private,separators=(',',':'))+'\n')
