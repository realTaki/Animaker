"""Source-neutral-only cloud parity, exact source-roster and observed support lock. No target field accessed."""
from model import *
import resource,time
s=time.monotonic();g=load(raw(),False);assert not g['truth'];P,F=g['P'],g['T'];L,C,O=domains(g);a,b,own,gs=fields(g)
out=Path('neutral-observations');out.mkdir(exist_ok=False)
m=[]
for k in TRAIN:
 M,h,dep=obs_mask(g,P,k);m.append(M);Image.fromarray(M.astype('u1')*255).save(out/f'mask-{k[1]}.png');Image.fromarray(clay(P,F[O],h,cam(k))).save(out/f'clay-{k[1]}.png')
o=observe(*m);sections=x_sections(g,o['actualRows']);p=predict(P,sections);v=np.array(o['actualObservedValuesM'])
# Source-only continuous section solver has subpixel raster bias; subtract exact neutral bias later in both arms.
assert np.max(abs(p-v))<=2*D0
r={'actualSourceFBXSHA':sha(raw()),'actualSourceNeutralOnly':True,'actualOriginalNativeAttrs':attrs(g),'actualDomain':{'localV':int(L.sum()),'coreV':int(C.sum()),'localIncidentT':int(L[F].any(1).sum()),'coreIncidentT':int(C[F].any(1).sum()),'isolatedObsT':int(O.sum())},'actualTrainCamera':[cam(k).describe()for k in TRAIN],'actualHeldCamera':[cam(k).describe()for k in HELD],'actualNeutralMeasured':o,'actualNeutralContinuous':p.tolist(),'actualNeutralRasterBiasMM':((p-v)*1000).tolist(),'actualProfileSupport':{'Amax':float(a.max()),'Bmax':float(b.max()),'ownerCoreMinMeanMax':[float(own[C].min()),float(own[C].mean()),float(own[C].max())],'nativeExactCoincidentGroups':int(len(gs)),'tiedLocalGroups':int(sum(bool(L[k].any())for k in gs)),'AfieldSHA':ah(a),'BfieldSHA':ah(b)},'actualObservationFiles':{x.name:hf(x)for x in out.iterdir()},'elapsedS':time.monotonic()-s,'processMaxRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
wr('neutral-qualification.json',r);print({k:v for k,v in r.items()if k not in ('actualOriginalNativeAttrs','actualTrainCamera','actualHeldCamera')},flush=True)
