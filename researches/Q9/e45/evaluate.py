"""Actual independent withheld author shape truth and native contact/held pose checks after candidate freeze."""
from source import *
from raster import *
from readback import check
from strict_crossing_gate import exact
import time
def J(k):return json.load(open(D/k))
def stats(v):
 x=np.asarray(v,float);return {'RMS':float(np.sqrt(np.mean(x*x))),'P95':float(np.percentile(x,95)),'max':float(x.max()),'mean':float(x.mean())}
def iou(a,b):return float((a&b).sum()/max((a|b).sum(),1))
def pairs(P,d):
 f=d['F'];chosen=np.all(d['footMask'][f],axis=1);r=exact(P,f,chosen);return r,{tuple(map(int,x))for x in r}
def deg(P,F):return set(np.flatnonzero(np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)<=1e-12).tolist())
def pose_metrics(src,v,d):
 e=np.linalg.norm(v-src,axis=1)*1000;P=d['P'];left=d['leftMask'];return {'actualLeftFootErrorMm':stats(e[left]),'actualBilateralFootErrorMm':stats(e[d['footMask']]),'actualOutsideFootVsTrueTargetMm':stats(e[~d['footMask']]),'actualHeelRegionErrorMm':stats(e[left&(P[:,2]<=0)]),'actualForefootRegionErrorMm':stats(e[left&(P[:,2]>=.055)])}
if __name__=='__main__':
 for line in (D/'candidate-freeze.sha256').read_text().splitlines():
    h,f=line.split(maxsplit=1);assert S(D/f)==h
 c=cfg();p,z=source();fit=J('fit-result.json');cr=J('candidate-receipt.json');models={a:PosedGLB(D/'candidates'/f'{a}.glb')for a in ('A','B')};checks={}
 for a,m in models.items():
    assert S(D/'candidates'/f'{a}.glb')==cr['arms'][a]['actualCandidateSHA256'];checks[a]=check(p,z,c,fit['arms'][a]['best']['coefficients'],m,cr['arms'][a])
 O=D/'private-held';O.mkdir(exist_ok=False);rows=[];t0=time.monotonic();nativePos={}
 for ca in c['heldPoseCases']:
    T,devT=name_pose(p,z,{c['target']:1},ca);neutral,dev0=name_pose(p,z,{},ca);vals={};raws={}
    for a,m in models.items():
       v,dd=name_pose(m,z,{cr['arms'][a]['actualNativeAddedTargetName']:1},ca);assert np.array_equal(v[~z['footMask']],neutral[~z['footMask']]);vals[a]=v
    ref,Sref=pairs(T,z);base,Sbase=pairs(neutral,z);deg0=deg(T,z['F']);row={'case':ca,'actualSourceTargetRawDuplicateMaxM':devT,'actualOriginalNeutralRawDuplicateMaxM':dev0,'actualAuthorTargetStrictPairCount':len(ref),'actualNeutralSourceStrictPairCount':len(base),'actualAuthorNovelRelativeNeutral':len(Sref-Sbase),'actualAuthorTargetDegenerateFaces':len(deg0),'arms':{}}
    for a,v in vals.items():
       pp,ss=pairs(v,z);dv=deg(v,z['F']);r=pose_metrics(T,v,z);r.update({'actualNativeOutsideFootVsNeutralExact':True,'actualStrictSourcePairCount':len(pp),'actualNovelVsAuthorTargetExactOriginalPairs':len(ss-Sref),'actualLostVsAuthorTargetExactOriginalPairs':len(Sref-ss),'actualNewVsNeutralExactOriginalPairs':len(ss-Sbase),'actualNewDegenerateVsAuthorTargetExactFaceIDs':len(dv-deg0),'actualFirstNovelFacePairsVsAuthorTarget':sorted(ss-Sref)[:8]})
       row['arms'][a]=r;raws[a]=pp
    np.savez_compressed(O/f'{ca["id"]}.npz',targetStrict=ref,neutralStrict=base,A=raws['A'],B=raws['B'])
    if ca['id']=='rest':nativePos={'target':T,'neutral':neutral,**vals}
    rows.append(row);print(ca['id'],row,flush=True)
 F=z['F'][z['roi']];views=[]
 for cam in c['heldCameras']:
    m=mask(nativePos['target'],F,c,cam);assert m.any()
    obs={a:mask(nativePos[a],F,c,cam)for a in ('A','B')};views.append({'actualHeldCamera':cam,'actualTrueTargetMaskPixels':int(m.sum()),'actualTrueTargetBoundaryClipped':border(m),'actualTargetHeldMaskSHA256':digest(m.astype(np.uint8)),'arms':{a:{'actualHeldROIVisibleIoU':iou(m,v),'actualCandidateMaskBoundaryClipped':border(v),'actualCandidateMaskSHA256':digest(v.astype(np.uint8))}for a,v in obs.items()}})
    np.savez_compressed(O/f'held-{cam["id"]}.npz',target=m,**obs)
 rest=rows[0];assert rest['case']['id']=='rest';A=rest['arms']['A'];B=rest['arms']['B'];whole=pose_metrics(nativePos['target'],nativePos['neutral'],z)
 # Verify sanitized fitted world source basis yields actual native candidate morph poses at default rest.
 d=np.load(D/'allowed/basis.npz');err={}
 for a in ('A','B'):
    coeff=fit['arms'][a]['best']['coefficients'];estimate=d['P']+np.einsum('i,ijk->jk',coeff,d['allowedBasis']);err[a]=float(np.linalg.norm(nativePos[a]-estimate,axis=1).max()*1000)
 g={'G1 actual native original raw source prefix, original 98 authored keys and full native I/P/rig exact; actual localized candidate morphology and shared fit native readback':all(all(v.values())for v in checks.values())and max(err.values())<=.01,
 'G2 true withdrawn author native rest left-foot correspondence RMS B<=.8A, B absolute RMS<=2mm/P95<=4mm':B['actualLeftFootErrorMm']['RMS']<=.8*A['actualLeftFootErrorMm']['RMS'] and B['actualLeftFootErrorMm']['RMS']<=2 and B['actualLeftFootErrorMm']['P95']<=4,
 'G3 true author heel/forefoot source anatomical region P95 B each<=A+.25mm; native held pose left-foot B RMS<=3mm/P95<=5mm':all(B[k]['P95']<=A[k]['P95']+.25 for k in ('actualHeelRegionErrorMm','actualForefootRegionErrorMm')) and all(x['arms']['B']['actualLeftFootErrorMm']['RMS']<=3 and x['arms']['B']['actualLeftFootErrorMm']['P95']<=5 for x in rows),
 'G4 five actual held calibrated target silhouette masks B mean IoU>=.97/all>=.95 and each B noninferior A-.005':np.mean([x['arms']['B']['actualHeldROIVisibleIoU']for x in views])>=.97 and all(x['arms']['B']['actualHeldROIVisibleIoU']>=.95 and x['arms']['B']['actualHeldROIVisibleIoU']>=x['arms']['A']['actualHeldROIVisibleIoU']-.005 and not x['arms']['B']['actualCandidateMaskBoundaryClipped']and not x['actualTrueTargetBoundaryClipped']for x in views),
 'G5 zero novel exact original native contact face IDs against true author target and no novel degenerate IDs all four actual source/diagnostic poses':all(x['arms']['B']['actualNovelVsAuthorTargetExactOriginalPairs']==0 and x['arms']['B']['actualNewDegenerateVsAuthorTargetExactFaceIDs']==0 for x in rows),
 'G6 equal actual33 unique model forward proposal budget and both <=60s fit':all(v['actualUniqueForwardEvaluations']==33 and v['actualFitWithin60s']for v in fit['arms'].values())}
 g={k:bool(v)for k,v in g.items()}
 result={'scope':'Actual known source same-author foot function approximation; true author Highheels was withheld from fitter, only two source-rendered masks/intervals. True held author native shape, masks and physical pose from exact original native source after candidate freeze. New append-only actual native source function P/N from permitted basis, no whole role modeling. Native toe flex is explicit source rig diagnostic, not captured motion. Original source Highheels physical contacts retained separately, strict exact original face IDs at selected poses only.','actualPreregSHA256':S(D/'prereg.sha256'),'actualOriginalSourceSHA256':EXPECTED['native'],'actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualFitResultSHA256':S(D/'fit-result.json'),'actualOriginalSourceTargetRestGeometrySHA256':digest(nativePos['target'].astype('<f8')),'actualOriginalNeutralVsAuthorTarget':whole,'actualExactNativeReadback':checks,'actualFitSanitizedVsNativeRestWorldMaxMm':err,'actualRestAndHeldNativePoses':rows,'actualHeldMasks':views,'actualGeometryAndEvaluationWallSeconds':time.monotonic()-t0,'actualPrivateWitnessSHA256':{f.name:S(f)for f in sorted(O.iterdir())},'gates':g,'passed':sum(g.values()),'total':len(g),'strictPass':all(g.values())}
 (D/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(g,result['passed'],result['total'],flush=True)
