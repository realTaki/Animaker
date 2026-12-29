"""Post-evaluation localization of remaining physical IDs; no candidate changes."""
import sys,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent;sys.path.insert(0,str(Path(sys.argv[1])/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact
a=np.load(R/'private/fit-input.npz');F=a['garment_F'];models={k:PosedGLB((D if k=='C'else R)/'private'/f'{k}.glb')for k in ('source','B','C')};idx={k:np.unique(np.load((D if k=='C'else R)/'private'/f'{k}-raw-map.npz')['garment_raw'],return_index=True)[1]for k in models}
r=json.load(open(D/'result-c.json'));out=[]
for row in r['states']:
 if row['C']['new_self_pairs']==0:continue
 clip={'rest':None,'bend':'Bend','side':'Side'}[row['pose']]
 def pts(k):return next(x.points for x in models[k].parts(morphs=dict(zip(('Chest_L','Spine_L'),row['weights'])),clip=clip,time=row['pose_time'])if x.name=='garment/0')[idx[k]]
 p={k:pts(k)for k in models};pairs={k:exact(q,F,np.ones(len(F),bool))for k,q in p.items()};rec={'shape':row['shape'],'pose':row['pose'],'fresh_held':row['fresh_held'],'totals':{k:len(v)for k,v in pairs.items()}}
 for k in ('B','C'):
  new=sorted(set(map(tuple,pairs[k]))-set(map(tuple,pairs['source'])))
  rec[k]={'new_pair_IDs':[list(map(int,x))for x in new],'pair_centroid_m':[p[k][F[list(x)]].mean((0,1)).tolist()for x in new]}
 out.append(rec)
(D/'failure-c-diagnosis.json').write_text(json.dumps({'scope':'Existing actual C frozen output native strict witnesses, face pair centroid not intersection; no score change','remaining':out},indent=2)+'\n')
