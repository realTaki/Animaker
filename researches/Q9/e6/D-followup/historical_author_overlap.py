"""Read-only *already exposed* actual author source contacts for the alternate pair, no candidate fit."""
import sys,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent;sys.path.insert(0,str(Path(sys.argv[1])/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact
a=np.load(R/'private/fit-input.npz');F=a['garment_F']
target=PosedGLB(R/'private/source.glb');raw=np.load(R/'private/source-raw-map.npz')['garment_raw'];_,i=np.unique(raw,return_index=True)
pre=json.load(open(D/'physical-feasibility.json'));out=[]
for row in pre['new_pair_against_C_and_neutral']:
 p=row['pose'];weights=row['shape'];cl={'rest':None,'bend':'Bend','side':'Side','bendhalf':'Bend','sidehalf':'Side'}[p];t=.5 if p.endswith('half')else (1 if cl else 0)
 pts=next(z.points for z in target.parts(morphs=dict(zip(['Chest_L','Spine_L'],weights)),clip=cl,time=t)if z.name=='garment/0')[i]
 pairs=set(map(tuple,exact(pts,F,np.ones(len(F),bool))));new=[tuple(k)for k in row['pairs']]
 out.append({'historical_shape':weights,'pose':p,'actual_source_self_total':len(pairs),'alternate_pairs':[{'face_ids':list(k),'actual_source_author_already_has_pair':k in pairs}for k in new]})
r={'scope':'Post-feasibility already-observed original source author diagnostic only; not a fit input or new held test','states':out,'alternate_source_new_count':sum(not k['actual_source_author_already_has_pair']for r in out for k in r['alternate_pairs'])}
(D/'historical-author-overlap.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
