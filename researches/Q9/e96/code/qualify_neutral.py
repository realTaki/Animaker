"""Original actual neutral-only measured source geometry and region; target field never requested."""
from model import *
g=load(raw(),target=False);assert not g['truth'];P=g['P'];F=g['T'];foot,obs,loc,core=domains(g)
assert [int(x.sum())for x in(foot,obs,loc,loc[F].any(1))]==[1061,2140,166,407]
out=D/'neutral-observations';out.mkdir(exist_ok=False);masks={}
for k,name in zip(TRAIN,('top','profile')):
 a=isolated_mask(g,P,k);p=out/f'neutral-{name}.png';Image.fromarray(a.astype(np.uint8)*255).save(p);masks[name]=a
z=observes(masks['top'],masks['profile'])
# Neutral actual raw-index connected owner and same-owner bit-identical coincidence groups.
e=np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]));n,cc=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(P),len(P))),directed=False)
d=collections.defaultdict(list)
for i,row in enumerate(P):
 d[(int(cc[i]),row.tobytes())].append(i)
du=[[int(i)for i in x]for x in d.values()if len(x)>1 and loc[x].any()]
b=np.asarray(z['actualSupportXYBoundsM']);center=(b[:,[0,2]]+b[:,[1,3]])/2;origin=center.mean(0)
assert len(np.flatnonzero(core))>=40 and (P[loc,1].max()<.122) and all(loc[x].all()for x in du)
r={'actualSourceFBXSHA':sha(raw()),'actualOriginalVT':[len(P),len(F)],'actualOriginalNativeAttrs':attrs(g),'actualKnownSourceIsolatedOriginalFootV':int(foot.sum()),'actualSourceIsolatedOriginalFaceCount':int(obs.sum()),'actualKnownSourceFootFaceRosterSHA':ah(obs),'actualLocalV':int(loc.sum()),'actualLocalIncidentT':int(loc[F].any(1).sum()),'actualCoreV':int(core.sum()),'actualCoreIncidentT':int(core[F].any(1).sum()),'actualCoreNeutralRangeXYZM':[P[core].min(0).tolist(),P[core].max(0).tolist()],'actualFixedRegionNativeMaskSHA':ah(loc),'actualFixedCoreNativeMaskSHA':ah(core),'actualSameOwnerSourceNeutralCoincidentLocalGroups':du,'actualKnownNeutralSourceTopProfile':z,'actualKnownNeutralProfileMeanCenterXYM':origin.tolist(),'actualKnownNeutralRasterSHA':{name:hf(out/f'neutral-{name}.png')for name in masks},'actualOriginalTargetSparseMetadataOnly':g['meta']['Foot_Slim'],'scope':'Actual fixed source-only isolated positive foot original native face roster by neutral source coordinates, genuine binary top and profile; known neutral geometry, no original target field. Prior Q10/e11 shape source exposure disclosed.'}
wr(D/'neutral-qualification.json',r);print('source neutral qualification',hf(D/'neutral-qualification.json'),{k:r[k]for k in ('actualLocalV','actualLocalIncidentT','actualCoreV','actualCoreIncidentT','actualSameOwnerSourceNeutralCoincidentLocalGroups','actualKnownNeutralSourceTopProfile')})
