"""Revised source-only neutral readback after provisional arbitrary count miss, exact original region/masks."""
from model import *
import subprocess
subprocess.run(['sha256sum','-c','neutral-preflight.sha256'],cwd=D,check=True)
a=raw();g=load(a,target=False);P=g['P'];F=g['T'];assert not g['truth']
sections=[exact_section(P,F,y)for y in NEUTRAL_KNOTS];assert all(z['actualRawSectionConnectedComponents']==1 and z['allSectionNodeDegree2']and z['actual72NeutralRaysSingleCrossing']for z in sections)
m=[];hs=[]
for y in TRAIN:
 p=D/'neutral-observations'/f'neutral-{y}.png';x=np.asarray(Image.open(p));assert x.shape==(N,N)and np.all(np.isin(x,[0,255]));m.append(x>0);hs.append(hf(p))
o=observe(m);local=(P[:,1]>BOUND[0])&(P[:,1]<BOUND[1]);core=(P[:,1]>=CORE[0])&(P[:,1]<=CORE[1]);counts=np.histogram(P[local,1],bins=np.linspace(*BOUND,9))[0]
assert int(local.sum())==76 and int(core.sum())==54 and counts.tolist()==[20,17,12,6,7,7,5,2]
res={'actualSourceFBXSHA':sha(a),'actualOriginalNativeVT':[len(P),len(F)],'actualSourceNeutralAttrs':attrs(g),'actualKnownNeutralSections':sections,'actualKnownNeutralRasterSupport':o,'actualNeutralObservationPNG':hs,'actualFixedLocalV':int(local.sum()),'actualFixedCoreV':int(core.sum()),'actualFixedLocalIncidentT':int(local[F].any(1).sum()),'actualFixedCoreIncidentT':int(core[F].any(1).sum()),'actualEightYBandNativeV':counts.tolist(),'actualProvisionalSourceOnlyMinimum80Miss':True,'originalNeutralPreflightSealSHA':hf(D/'neutral-preflight.sha256'),'actualSourceNeutralRevisedQualified':True,'actualTargetNativeSparseMetadataOnly':{k:g['meta'][k]for k in KEYS},'scope':'Parent approved revised neutral-only scope based on actual observed 76/54 native vertices and exact closed, single-ray source sections. Same original region, topology, source masks; no widened region, subdivision, target observation, or current target Shape Vertices extraction. Reused saved original neutral PNG bytes without rerender.'}
wr(D/'neutral-qualification.json',res);print(hf(D/'neutral-qualification.json'),len(sections),int(local.sum()),int(core.sum()),counts.tolist(),flush=True)
