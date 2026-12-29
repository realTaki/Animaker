"""Frozen known unilateral bilateral composition; selected original bilateral truth not extracted."""
from model import *
import subprocess,time
subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);start=time.monotonic();q=json.loads((D/'source-qualification.json').read_text());a=raw();g=load(a,target=False);assert attrs(g)==q['actualOriginalSourceAttrs']and all(not v['truth']for v in g.values());c=g['clothes'];out=D/'frozen';out.mkdir(exist_ok=False);res={}
for k in TARGETS:
 l,r=c['known'][k+'_L'],c['known'][k+'_R'];eq=known_overlap(l,r);ov=eq&(np.linalg.norm(l,axis=1)>.00005);s=q['knownUnilateralSupportRows'][k]
 assert ah(l)==s['knownLeftFieldSHA']and ah(r)==s['knownRightFieldSHA']and ah(np.flatnonzero(eq))==s['exactCommonIndicesSHA']and ah(np.flatnonzero(ov))==s['significantCommonIndicesSHA']
 A=l+r;B=A.copy();B[eq]=l[eq];assert np.array_equal(A[~eq],B[~eq])and np.array_equal(B[eq],l[eq])
 t=q['targets'][k];assert t['actualNeutralIsolatedVisibilityQualified']
 ss={}
 for n,z in [('A',A),('B',B)]:
  p=out/f'{k}-{n}-delta.npy';np.save(p,z,allow_pickle=False);assert np.array_equal(np.load(p),z);ss[n]={'actualCandidateDPSHA':ah(z),'actualCandidateFileSHA':hf(p),'actualActiveV':int((np.linalg.norm(z,axis=1)>.00005).sum())}
 res[k]={'knownLRSHA':[ah(l),ah(r)],'exactSharedRowCount':int(eq.sum()),'significantExactSharedRowCount':int(ov.sum()),'exactSharedRowSHA':ah(np.flatnonzero(eq)),'significantSharedRowSHA':ah(np.flatnonzero(ov)),'actualNoChangeOutsideExactOverlap':True,'arms':ss}
p=out/'freeze.json';wr(p,{'sourceQualificationSHA':hf(D/'source-qualification.json'),'protocolSHA':hf(D/'protocol.md'),'sourceActualAttrs':attrs(g),'cases':res,'targetBilateralFieldsNeverExtracted':True,'elapsedS':time.monotonic()-start});print('actual freeze',hf(p),flush=True)
