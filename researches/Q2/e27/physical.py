"""One bounded post-fit physical diagnostic of exact frozen native GLB.
Does not tune or score alternative geometry; no source rig motion claim.
Strict crossings exclude exact tangencies and coplanar overlap."""
from pathlib import Path
import json,hashlib,time,resource,os,numpy as np
from evaluator import glb,combine,audit,sha
from strict_tools import exact,cross_exact
R=Path(__file__).resolve().parent
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});t=time.monotonic()
freeze=json.loads((R/'receipts/candidate-freeze.json').read_text())
assert all(sha(R/'candidate'/p)==h for p,h in freeze['files'].items())
parts,morphs,j=glb(R/'candidate/Fit.glb',R/'candidate/Fit.obj')
def weld(P,F):
 Q,I=np.unique(P,axis=0,return_inverse=True);return Q,I[F]
def posed(key):
 index=morphs.index(key)if key else None
 return [{**p,'P':p['P'] if index is None else p['P']+p['d'][index]}for p in parts]
rows=[]
for key in [None,'Blink','Mouth_Open']:
 p=posed(key);s=next(q for q in p if q['name']=='Surface');P,F=weld(s['P'],s['F'])
 # Source primitive is physically exact welded. Only skin rest/actual morph
 # states, no unsupported inferred native motion.
 ip=exact(P,F,np.ones(len(F),bool))
 methods={'key':key or 'neutral','skin':audit(s['P'],s['F']),'skinSelfStrictPairs':len(ip),'firstSkinStrictWitnessFaceIDs':ip[:20].tolist()}
 for name,roi in [('optics',lambda n:n.startswith(('Sclera','Iris','Pupil','Catchlight'))),('oral',lambda n:n.startswith(('Mouth_interior','Upper_enamel','Lower_enamel','Tongue')))]:
  Q,G,_=combine([a for a in p if roi(a['name'])]);Q,G=weld(Q,G)
  c=cross_exact(P,F,Q,G)
  methods['skinX'+name+'StrictPairs']=len(c);methods['first'+name+'StrictWitnessFaceIDs']=c[:20].tolist()
 methods['mouthInterior']=audit(next(q for q in p if q['name']=='Mouth_interior')['P'],next(q for q in p if q['name']=='Mouth_interior')['F'])
 rows.append(methods)
 print(key or 'neutral','skin',len(ip),'optical',methods['skinXopticsStrictPairs'],'oral',methods['skinXoralStrictPairs'],'boundary cycles',[(r['vertices'],r['cycle'])for r in methods['skin']['boundaryComponentsExactWeld']],flush=True)
 # Append per completed state so timeout retains genuine measured evidence.
 (R/'receipts/physical-progress.json').write_text(json.dumps({'rows':rows,'candidateSHA':freeze['files']['Fit.glb'],'scope':'strict nonadjacent candidate skin self and cross actual named optical/oral primitive groups; native morph endpoints not captured motion; physical closure not proof of no contacts','wallSec':time.monotonic()-t,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2))
(R/'receipts/physical.json').write_bytes((R/'receipts/physical-progress.json').read_bytes())
print('completed actual bounded physical states',len(rows),time.monotonic()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

