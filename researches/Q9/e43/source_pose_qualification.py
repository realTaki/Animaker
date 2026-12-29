"""Source baseline only, locked true original native anatomical animation phases and actual proper contacts."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent; C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
m=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');S=np.load(D/'private-source-geometry.npz');P=S['P'];I=S['I'];ri=S['source_rawIDs'];fi=S['source_faceIDs'];r2p=S['raw_to_phys'];rim=S['rim'];first=np.zeros(len(P),int);first[r2p]=np.arange(len(ri))
clips=['Idle_Glove','Stroll_Loop','Run_Loop','Jump_Start']
roster=[{'name':'rest','clip':None,'time_s':0.}]+[{'name':f'{cn}@{f:.2f}','clip':cn,'time_s':f*m.clip_length(cn),'phase':f}for cn in clips for f in [.17,.46,.79]]
(D/'actual-fresh-source-pose-roster.json').write_text(json.dumps(roster,indent=2)+'\n')
def proper_contact(parts):
 p=parts['Torso/0'];coat=parts['Coat/0'];Q=p.points[ri[first]]
 actualSelf=exact(Q,I,np.ones(len(I),bool))
 lo=Q[I].reshape(-1,3).min(0);hi=Q[I].reshape(-1,3).max(0)
 ret={'hand_self':fi[actualSelf].tolist()}
 for name,other in [('TorsoContext',p),('CoatContext',coat)]:
  t=other.points[other.triangles];bound=((t.max(1)>=lo)&(t.min(1)<=hi)).all(1)
  if name=='TorsoContext':bound[fi]=False
  if bound.any():
   x=cross_exact(Q,I,other.points,other.triangles,selected_b=bound)
   ret[name]=np.c_[fi[x[:,0]],x[:,1]].tolist()
  else:ret[name]=[]
 return Q,ret
scores=[];Pprev=[];st=time.monotonic()
for r in roster:
 parts={p.name:p for p in m.parts(only=('Torso/0','Coat/0'),clip=r['clip'],time=r['time_s'])}
 Q,ids=proper_contact(parts);weld=float(np.max(np.linalg.norm(parts['Torso/0'].points[ri]-Q[r2p],axis=1))*1000)
 # source original motion is only target reference; no trained controls here.
 rec={**r,'source_true_native_duplicate_pose_mm_max':weld,'hand_self_pairs':len(ids['hand_self']),'hand_vs_actual_other_Torso_pairs':len(ids['TorsoContext']),'hand_vs_actual_Coat_pairs':len(ids['CoatContext'])}
 scores.append(rec)
 Pprev.append(ids)
 print(rec,flush=True)
out={'scope':'original actual selected native right glove vs self, unchanged other Torso and full actual Coat (exact bbox broadphase); no unrelated prop or full-role contacts; proper crossing only, tangent/coplanan/swept excluded. Baseline original pose evaluated before candidate; no selection based on crossings','elapsed_s':time.monotonic()-st,'states':scores,'source_rest_world_vs_original_local_P_mm':float(np.max(np.linalg.norm(m.parts(only=('Torso/0',))[0].points[ri[first]]-P,axis=1))*1000)}
(D/'source-pose-qualification.json').write_text(json.dumps(out,indent=2)+'\n')
(D/'private-source-pose-contact-identities.json').write_text(json.dumps(Pprev,separators=(',',':'))+'\n')
print('wall s',out['elapsed_s'],'rest raw→world mm',out['source_rest_world_vs_original_local_P_mm'])
