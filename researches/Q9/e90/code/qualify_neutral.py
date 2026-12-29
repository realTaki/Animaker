"""Original native source neutral only: exact real section topology and calibrated source raster observations."""
from model import *
a=raw();g=load(a,target=False);P=g['P'];F=g['T'];assert not g['truth']
sections=[exact_section(P,F,y)for y in NEUTRAL_KNOTS]
assert all(z['actualRawSectionConnectedComponents']==1 and z['allSectionNodeDegree2']and z['actual72NeutralRaysSingleCrossing']for z in sections),sections
out=D/'neutral-observations';out.mkdir(exist_ok=False);m=[];hs=[]
for y in TRAIN:
 h,_=render(g,P,y);z=h>=0;p=out/f'neutral-{y}.png';Image.fromarray(z.astype(np.uint8)*255).save(p);m.append(z);hs.append(hf(p))
o=observe(m)
local=(P[:,1]>BOUND[0])&(P[:,1]<BOUND[1]);core=(P[:,1]>=CORE[0])&(P[:,1]<=CORE[1]);assert local.sum()>=80 and core.sum()>=40
res={'actualSourceFBXSHA':sha(a),'actualOriginalNativeVT':[len(P),len(F)],'actualSourceNeutralAttrs':attrs(g),'actualKnownNeutralSections':sections,'actualKnownNeutralRasterSupport':o,'actualNeutralObservationPNG':hs,'actualFixedLocalV':int(local.sum()),'actualFixedCoreV':int(core.sum()),'actualTargetNativeSparseMetadataOnly':{k:g['meta'][k]for k in KEYS},'scope':'Known original native neutral Body only (same source previously studied). Current dedicated neutral decoder does not access original selected target Shape Vertices. Actual donor plane geometry and source raster only.'}
wr(D/'neutral-qualification.json',res);print(hf(D/'neutral-qualification.json'),len(sections),'closed one-component star sections',int(local.sum()),int(core.sum()),o,flush=True)
