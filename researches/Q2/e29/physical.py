"""Independent proper-crossing checks of exact three static exported procedural states.
No claim the snapshots are the full official slider GLB or source-captured animation."""
import sys,json,time,resource,os,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent;E=R.parent/'e27';sys.path.insert(0,str(E))
from evaluator import glb,combine,audit,sha
from strict_tools import exact,cross_exact
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});t=time.monotonic()
fr=json.loads((R/'candidate-freeze.json').read_text());assert all(sha(R/'candidate'/k)==v for k,v in fr['files'].items())
def weld(P,F):
 q,i=np.unique(P,axis=0,return_inverse=True);return q,i[F]
rows=[]
for name in ['Fit','Blink','Mouth_Open']:
 parts,_,_=glb(R/'candidate'/(name+'.glb'),R/'candidate'/(name+'.obj'))
 s=next(q for q in parts if q['name']=='Surface');p,f=weld(s['P'],s['F']);ip=exact(p,f,np.ones(len(f),bool))
 row={'state':name,'skin':audit(s['P'],s['F']),'skinSelfStrict':len(ip),'allPartsAudit':[{'name':q['name'],**audit(q['P'],q['F'])}for q in parts]}
 for k,roi in [('optics',lambda n:n.startswith(('Sclera','Iris','Pupil','Catchlight'))),('oral',lambda n:n.startswith(('Mouth_interior','Upper_enamel','Lower_enamel','Tongue')))]:
  Q,G,_=combine([a for a in parts if roi(a['name'])]);Q,G=weld(Q,G);c=cross_exact(p,f,Q,G);row['skinX'+k+'Strict']=len(c)
 rows.append(row);print(name,'skin',len(ip),'optic',row['skinXopticsStrict'],'oral',row['skinXoralStrict'],'boundary cycles',[(q['vertices'],q['cycle'])for q in row['skin']['boundaryComponentsExactWeld']],flush=True)
 (R/'physical-progress.json').write_text(json.dumps({'rows':rows,'wallSec':time.monotonic()-t,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2))
(R/'physical.json').write_bytes((R/'physical-progress.json').read_bytes())

