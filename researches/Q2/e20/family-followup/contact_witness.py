"""Read-only diagnosis of already evaluated true geometry contact witness; no new candidate or fit."""
from pathlib import Path
import json,sys,hashlib,numpy as np
D=Path(__file__).resolve().parent;O=D.parent;sys.path.insert(0,str(O))
from model import Model,KEYS
from base.qa.strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=Model();fr=json.loads((D/'results/C-freeze.json').read_text());rr=next(q for q in fr['cases']if q['case']=='case02');w=np.asarray(rr['coefficients']);q=np.load(D/'results/candidate-private/case02-C-nativeP.npy');assert sha(D/'results/candidate-private/case02-C-nativeP.npy')==rr['nativeCandidatePSHA']
t=np.load(O/'truth-private/case02-nativeP.npy');truth=json.loads((O/'truth-private/author-targets.json').read_text())['case02'];tw=np.array([truth['actualNonzeroAuthorWeights'].get(k,0.)for k in KEYS]);F=m.allF[m.componentTI[0]]
old=set(map(tuple,exact(t,F,np.ones(len(F),bool))));new=set(map(tuple,exact(q,F,np.ones(len(F),bool))));novel=np.array(sorted(new-old));vid=np.unique(F[novel.ravel()]);diff=w-tw;deltas=diff[:,None,None]*m.basis
cnt={k:{'nonzeroIncidentVertices':int((np.linalg.norm(deltas[i,vid],axis=1)>1e-10).sum()),'maxActualIncidentContributionMM':float(np.linalg.norm(deltas[i,vid],axis=1).max()*1000)}for i,k in enumerate(KEYS)}
cent=np.array([q[F[a]].mean(0) for a in novel.ravel()]);out={'actualNovelSkinStrictPairCount':len(novel),'uniqueIncidentVertices':len(vid),'actualIncidentYRangeM':[float(cent[:,1].min()),float(cent[:,1].max())],'actualIncidentXRangeM':[float(cent[:,0].min()),float(cent[:,0].max())],'actualPerKeyDifferenceAtPhysicalWitness':cnt,'maxIncidentNetDeltaMM':float(np.linalg.norm(q[vid]-t[vid],axis=1).max()*1000),'note':'Actual novel skin-only pair witnesses compared exact source author vs frozen C, no new candidate. Key contributions computed on actual incident vertices; small geometric source displacement may produce topology-level crossing change near collapsed lid, not absence of intersection tolerance guarantee.'}
(D/'results/contact-witness.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
