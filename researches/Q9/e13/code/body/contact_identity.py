"""Independent readback of exact retained source-face pair IDs, no new fitting or render."""
import sys,json,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;sys.path.insert(0,str(Path(sys.argv[1])/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact
states=['rest','Elbow_L_60','Knee_L_60','Finger_L_curl','Combined_L','All_M_half']
names=['PC-original-copy','PC-13000','PC-12126'];models={}
for n in names:
 m=PosedGLB(D/(n+'.glb'));l=np.load(D/(n+'-lineage.npz'));v=l['render_source_vertex'];_,first,rev=np.unique(v,return_index=True,return_inverse=True);F=rev[l['render_I']];ids=l['physical_source_face'];models[n]=(m,first,F,ids)
result={};prior=json.loads((D/'evaluation.json').read_text())
for s in states:
 z={}
 for n,(m,first,F,ids)in models.items():
  p=m.parts(morphs={'All_M':.5})[0].points if s=='All_M_half'else (m.parts()[0].points if s=='rest'else m.parts(clip=s,time=1)[0].points)
  actual=exact(p[first],F,np.ones(len(F),bool));assert len(actual)==prior['state_metrics'][s][n]['strict_pairs']
  z[n]={tuple(sorted(x))for x in ids[actual].tolist()}
 base=z[names[0]]
 result[s]={n:{'strict_pairs':len(z[n]),'same_source_face_pair_ids':len(z[n]&base),'added_source_face_pair_ids':len(z[n]-base),'lost_source_face_pair_ids':len(base-z[n])}for n in names}
 print(s,result[s],flush=True)
(D/'contact-identity.json').write_text(json.dumps({'scope':'Exact whole native source face pair identity mapping at six fixed sampled states; same source IDs may carry changed corners outside protected regions. No swept collision or absolute acceptance.','states':result},indent=2)+'\n')
