"""One frozen primary evaluation. Actual stock/native mask and normal diagnostics."""
from owner_source import *
from scipy.ndimage import binary_erosion
def J(p):return json.load(open(D/p))
def iou(a,b):
 u=int((a|b).sum());return float((a&b).sum()/u)if u else None
def owner(x,node):return (x['owner'][...,0]==((node+1)&255))&(x['owner'][...,1]==(((node+1)>>8)&255))&(x['owner'][...,2]==0)
def image(a,b):
    m=np.any(a['owner'][...,:3]!=0,axis=2);n=np.any(b['owner'][...,:3]!=0,axis=2);u=m|n
    e=np.abs(a['color'][...,:3].astype(float)-b['color'][...,:3].astype(float));parts={}
    for name,i in zip(NAMES,(248,285)):
        x,y=owner(a,i),owner(b,i);core=binary_erosion(x&y,structure=np.ones((3,3),bool),border_value=0);nx=a['normal'][core,:3].astype(float)/127.5-1;ny=b['normal'][core,:3].astype(float)/127.5-1
        lx=np.linalg.norm(nx,axis=1);ly=np.linalg.norm(ny,axis=1);assert np.all(lx>0)and np.all(ly>0)
        ang=np.degrees(np.arccos(np.clip(np.sum(nx*ny,axis=1)/np.maximum(lx*ly,1e-30),-1,1)))
        parts[name]={'actualSourceVisiblePixels':int(x.sum()),'actualCandidateVisiblePixels':int(y.sum()),'actualSourceVisibleOwnerQualified':int(x.sum())>=100,'actualOwnerIoU':iou(x,y),'actualErodedCommonVisibleOwnerNormalPixels':int(core.sum()),'actualNormalAngleP95Deg':float(np.percentile(ang,95))if len(ang)else None,'actualNormalAngleMaxDeg':float(ang.max())if len(ang)else None,'actualNormalAngleMeanDeg':float(ang.mean())if len(ang)else None}
    return {'actualWholeForegroundIoU':iou(m,n),'actualForegroundUnionRGBMAE255':float(e[u].mean()),'actualOwnerAndNativeSmoothNormalDiagnostic':parts}
if __name__=='__main__':
 for l in (D/'prereg.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert S(D/p)==h
 cfg=J('config.json');c=J('candidate-receipt.json');g=J('geometry-result.json');b=J('held-render/receipt.json');q=J('qualification.json');assert g['actualCandidateReceiptSHA256']==S(D/'candidate-receipt.json')
 assert len(b['records'])==16 and len({z['id']for z in b['records']})==16 and set(b['actualFrameNPZSHA256'])=={z['id']for z in b['records']}
 assert b['inputSHA256']=={'A':SH,'B':c['actualCandidateSHA256']};rows=[];world={}
 for ca in cfg['heldStates']:
    z={a:next(r for r in b['records']if r['id']==a+'-'+ca['id'])for a in ('A','B')};assert z['A']['actualCamera']==z['B']['actualCamera']
    X={a:np.load(D/'held-render'/f'{a}-{ca["id"]}.npz')for a in z}
    for a in z:assert S(D/'held-render'/f'{a}-{ca["id"]}.npz')==b['actualFrameNPZSHA256'][z[a]['id']]and z[a]['actualProtectedVertexCount']==180386
    rows.append({'case':ca,'actualNativeAllProtectedExteriorAndOutsideWorldSHAExact':z['A']['actualProtectedOutsideAndExteriorWorldFloat32SHA256']==z['B']['actualProtectedOutsideAndExteriorWorldFloat32SHA256'],'actualSourceWholeWorldSHA256':z['A']['actualNativeWorldFloat32SHA256'],'actualBWholeWorldSHA256':z['B']['actualNativeWorldFloat32SHA256'],'actualImage':image(X['A'],X['B'])})
    world[ca['id']]=z['A']['actualNativeWorldFloat32SHA256']
 r=g['heldAggregate'];phys=g['allStateShellContactSummary'];nt={n:sum(x['actualImage']['actualOwnerAndNativeSmoothNormalDiagnostic'][n]['actualSourceVisibleOwnerQualified']for x in rows)for n in NAMES}
 checks=g['actualRawNativeReadback'];gates={
 'G1 exact native legal source-owner J/W only, all outside/native metadata/attributes/index/rig, exterior and rim vertices and exact duplicate closure':checks['actualNativeOriginalMetadataExactExceptChangedAccessorMinMax']and checks['actualEveryOutsideSelectedJOINTS_WEIGHTSRawAccessorAndBufferExact']and checks['actualOriginalNativeAllPIUVNRigAndAnimationExact']and all(x['actualOriginalAllIndexArraysExact']and x['actualFullOutsideWorldAndOuterRimVertexArraysExact']and all(v['actualAllOuterGeometricFacesUnitNormalsExact']and v['actualCandidateDuplicateSeamMaxM']<=1e-8 for v in x['shells'].values())for x in g['actualRows'])and all(v['actualAllExactDuplicateRawJAndWSlots']for v in checks['shells'].values()) and b['roles']['A']==b['roles']['B'],
 'G2 each shell actual held nominal original material thickness magnitude deviation P95 <=0.5 A and <=0.25mm; all-state min gap >=0.9mm':all(r['B'][n]['heldAbsoluteNominalGapErrorMm']['P95']<=min(.5*r['A'][n]['heldAbsoluteNominalGapErrorMm']['P95'],.25)and phys[n]['actualAllStatesBMinGapMm']>=.9 for n in NAMES),
 'G3 exact unchanged original triangle IDs no newly negative gap-facing and original occurrence count nonincrease all states':all(z['actualNovelNegativeFacingExactFaceOccurrences']==0 and z['actualBNegativeFacingOccurrences']<=z['actualSourceNegativeFacingOccurrences']for z in phys.values()),
 'G4 zero novel exact original native triangle pair identities self, fixed outside original context and cross-shell all states':all(z[k]['actualNovelExactOriginalFacePairOccurrences']==0 for z in phys.values()for k in ('self','fixedContext'))and g['actualAllStatesBetweenShells']['actualNovelExactOriginalFacePairOccurrences']==0,
 'G5 no new actual degenerate source exact triangle IDs and count nonincrease all states':all(z['actualNovelDegenerateExactFaceOccurrences']==0 and z['actualBDegenerateOccurrences']<=z['actualSourceDegenerateOccurrences']for z in phys.values()),
 'G6 actual native protected consumer world SHA exact, whole mask IoU>=.995 and foreground color MAE<=2/255; each visible source mantle owner IoU>=.99 and eroded common actual smooth normal P95<=5deg':all(x['actualNativeAllProtectedExteriorAndOutsideWorldSHAExact']and x['actualImage']['actualWholeForegroundIoU']>=.995 and x['actualImage']['actualForegroundUnionRGBMAE255']<=2 and all(not v['actualSourceVisibleOwnerQualified']or (v['actualOwnerIoU']>=.99 and v['actualErodedCommonVisibleOwnerNormalPixels']>=100 and v['actualNormalAngleP95Deg']<=5)for v in x['actualImage']['actualOwnerAndNativeSmoothNormalDiagnostic'].values())for x in rows)and all(n>=2 for n in nt.values())
 }
 result={'scope':'Known actual native source with exact physical paired walls. Explicit source outer->inner native J/W copying only, source exterior and other owner geometry exactly protected. Source nominal raw material thickness known but no ground truth cloth dynamics or author intent. Common outer linear blended skin need not preserve gap length; true gap/facing and contacts evaluated. Seven native motion cases and rest diagnostic; thickness P95 only held, all other physical and rendering gates all eight. Exact original native face IDs, no swept contacts. Smooth native normal diagnostic is stock MeshNormalMaterial without textures (source materials have no normal textures), eroded visible common owner; geometric face normals independently measured. No claimed universal rule.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualGeometryResultSHA256':S(D/'geometry-result.json'),'actualNativeConsumerReceiptSHA256':S(D/'held-render/receipt.json'),'actualHeldGap':r,'actualPhysicalAllStates':phys,'actualBetweenShells':g['actualAllStatesBetweenShells'],'actualImageCases':rows,'actualDistinctSourceNativeHeldGeometries':len({world[x['id']]for x in cfg['heldStates']if x['clip']}),'actualSourceNativeMotionCaseCount':sum(x['clip']is not None for x in cfg['heldStates']),'actualDistinctSourceAllStateGeometries':len(set(world.values())),'actualQualifiedOwnerViewCounts':nt,'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values())}
 (D/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print('gap',r,'\nPhysical',phys,'\nGATES',gates,result['passed'],result['total'],'\nImage',rows,flush=True)
