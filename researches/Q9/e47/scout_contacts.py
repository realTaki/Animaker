"""Original source-only training physical context census; exact original proper crossing identities."""
from pathlib import Path
import sys,json,time
import numpy as np
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
D=Path(__file__).resolve().parent;m=PosedGLB(C/'dist/willow/willow-wardrobe.glb');s=np.load(D/'private-source-geom.npz');I=s['I'];ix=s['first']
tr=[('native_scene_neutral',None,0.)]+[(f'Cloth_turn_rest_{x}', 'Cloth turn and rest', x*m.clip_length('Cloth turn and rest'))for x in [.2,.4,.6]]
out=[];all_ids=[];st=time.monotonic()
for label,clip,t0 in tr:
 parts=m.parts(clip=clip,time=t0);leg=next(p for p in parts if p.name=='Bare leg r/0');P=leg.points[ix];lo=P.min(0);hi=P.max(0)
 pairs={'self':exact(P,I,np.ones(len(I),bool)).tolist()}
 owners_test=[];skip=0
 for p in parts:
  if p is leg:continue
  if np.any(p.points.max(0)<lo)or np.any(p.points.min(0)>hi):
   skip+=1;continue
  T=p.points[p.triangles];b=((T.max(1)>=lo)&(T.min(1)<=hi)).all(1)
  if not b.any():skip+=1;continue
  v=cross_exact(P,I,p.points,p.triangles,selected_b=b)
  owners_test.append((p.name,int(b.sum())))
  if len(v):pairs[p.name]=v.tolist()
 row={'source_native_label':label,'original_clip':clip,'actual_time':t0,'source_total_other_parts':len(parts)-1,'other_parts_bbox_disjoint':skip,'tested_other_parts':owners_test,'source_exact_proper_pair_counts':{k:len(v)for k,v in pairs.items()}}
 out.append(row);all_ids.append(pairs);print(label,row['source_exact_proper_pair_counts'],len(owners_test),flush=True)
(D/'source-training-contact-scout.json').write_text(json.dumps({'scope':'source only, native default plus prescribed development source phases; actual whole original source scene bbox conservative; selected exact position-weld leg self, other actual original parts, exact strict proper identity; not full source scene contact or held evaluation','elapsed_s':time.monotonic()-st,'rows':out},indent=2)+'\n')
(D/'private-source-training-contact-ids.json').write_text(json.dumps(all_ids,separators=(',',':'))+'\n');print('elapsed',time.monotonic()-st)
