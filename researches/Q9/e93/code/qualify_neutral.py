"""Neutral source only. Actual top raster and digit anatomical memberships; no target field/observation."""
from model import *
a=raw();g=load(a,target=False);assert not g['truth'];groups,meta,skin=memberships(g);P=g['P'];F=g['T'];m=mask(g,P,topcam())
out=D/'neutral-observations';out.mkdir(exist_ok=False);p=out/'Hand-neutral-top.png';Image.fromarray(m.astype(np.uint8)*255).save(p)
print('known source skin',skin,flush=True);print('actual known digit neutral geometry',meta,flush=True)
o=top_observe(m,meta)
# Source-only qualification: actual separated neutral tip support and physical source owner membership at tip.
for i,k in enumerate(DIGITS):
 q=meta[k];t=np.asarray(o['actualTopObservedXZ'][i]);d=np.linalg.norm(P[:,[0,2]]-t,axis=1);ii=d.argmin();q['actualObservedTipNearestNativeRowDistanceMM']=float(d[ii]*1000);q['actualObservedTipNearestKnownDigitWeight']=float(groups[k][ii]);assert q['actualObservedTipNearestNativeRowDistanceMM']<=3 and groups[k][ii]>=.7
loc=P[:,0]>WRIST[0];v=np.asarray(o['actualTopObservedXZ']);wrist=np.array([WRIST[0],float(np.mean(v[5:7,1]))])
X=(v-wrist)*wristfade(v[:,0])[:,None];assert np.linalg.matrix_rank(X)==2 and np.linalg.cond(X)<10
r={'actualOriginalSourceFBXSHA':sha(a),'actualOriginalNativeVT':[len(P),len(F)],'actualOriginalNativeAttrs':attrs(g),'actualKnownDigitSourceMetadata':meta,'actualLocalNativeSkinQualification':skin,'actualKnownNeutralTopObservation':o,'actualKnownNeutralTopPNGSHA':hf(p),'actualFixedWristAnchorXZ':wrist.tolist(),'actualTopAffineDesignCondition':float(np.linalg.cond(X)),'actualLocalOriginalIncidentT':int(loc[F].any(1).sum()),'actualOriginalTargetSparseMetadataOnly':g['meta']['Hand_M'],'scope':'Actual known original neutral source geometry and raw original digit skin membership, no selected original target Shape Vertices request or source target masks. Prior same-lineage Hand_M source target in e30; current source donor known only.'}
wr(D/'neutral-qualification.json',r);print('actual neutral qualification',hf(D/'neutral-qualification.json'),o,flush=True)
