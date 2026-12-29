"""Frozen held metrics; no score-driven selection or parameter change."""
from source import *
def J(p):return json.load(open(D/p))
def iou(a,b):
 u=int((a|b).sum());return float((a&b).sum()/u)if u else None
def owner(x,node):return (x['owner'][...,0]==((node+1)&255))&(x['owner'][...,1]==(((node+1)>>8)&255))&(x['owner'][...,2]==0)
def image(x,y):
 a=np.any(x['owner'][...,:3]!=0,axis=2);b=np.any(y['owner'][...,:3]!=0,axis=2);u=a|b
 e=np.abs(x['color'][...,:3].astype(float)-y['color'][...,:3].astype(float))
 same={}
 for n,k in zip(NAMES,(248,285)):
    m=owner(x,k);p=owner(y,k);same[n]={'actualSourcePixels':int(m.sum()),'actualCandidatePixels':int(p.sum()),'actualSourceOwnerQualified':int(m.sum())>=100,'actualIoU':iou(m,p)}
 return {'wholeForegroundIoU':iou(a,b),'foregroundUnionRGBMAE255':float(e[u].mean()),'actualOwnerMask':same}
if __name__=='__main__':
 for l in (D/'prereg.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert S(D/p)==h
 cfg=J('config.json');c=J('candidate-receipt.json');g=J('geometry-result.json');b=J('held-render/receipt.json');assert g['actualCandidateReceiptSHA256']==S(D/'candidate-receipt.json')
 assert len(b['records'])==18 and len({z['id']for z in b['records']})==18 and set(b['actualFrameNPZSHA256'])=={z['id']for z in b['records']}
 assert b['inputSHA256']['Original']==SH and all(b['inputSHA256'][a]==c['arms'][a]['actualCandidateSHA256']for a in ('A','B'))
 rows=[]
 for ca in cfg['heldStates']:
    z={a:next(r for r in b['records']if r['id']==a+'-'+ca['id'])for a in ('Original','A','B')}
    assert all(x['actualCamera']==z['Original']['actualCamera']for x in z.values())
    X={a:np.load(D/'held-render'/f'{a}-{ca["id"]}.npz')for a in z}
    for a in z:assert S(D/'held-render'/f'{a}-{ca["id"]}.npz')==b['actualFrameNPZSHA256'][z[a]['id']]
    rows.append({'actualCase':ca,'actualAllNativeConsumerWorldDigestsExact':len({x['actualNativeWorldFloat32SHA256']for x in z.values()})==1,'arms':{a:image(X['Original'],X[a])for a in ('A','B')}})
 r=g['heldAggregate'];a=r['A'];v=r['B'];source=r['Original'];nt={k:sum(x['arms']['B']['actualOwnerMask'][k]['actualSourceOwnerQualified']for x in rows)for k in NAMES}
 gates={
  'G1 all native non-index payload/metadata, exact full native pose P and outside I, closed paired cell/rim budget':all(x['actualOriginalStandardNativeJSONExact'] and x['actualAllOtherNativeArrayAndMetadataExact']for x in g['actualExactRawNativeReadback'].values())and all(y['actualExactAllNativeWorldVertices']and y['actualExactOutsideSourceTriangles']for y in g['heldRows'])and all(y['actualMantles']==b['roles']['Original']['actualMantles']and y['actualV']==b['roles']['Original']['actualV']and y['actualT']==b['roles']['Original']['actualT']for y in b['roles'].values()),
  'G2 pooled held B paired-wall hinge P95 <=.90 A and >30deg occurrence count nonincrease':v['pooledHingeDegrees']['P95']<=.90*a['pooledHingeDegrees']['P95'] and v['pooledHingeOver30Count']<=a['pooledHingeOver30Count'],
  'G3 pooled held B minimum-quality distribution P05 >= A-.02, no degenerate paired triangles':v['pooledQuality']['P05']>=a['pooledQuality']['P05']-.02 and all(s['arms']['B']['outline']['nativeMinimumTriangleAreaMm2']>0 for x in g['heldRows']for s in x['shells'].values()),
  'G4 zero source-relative new negative projected gap-facing wall cells (vertex gap unchanged)':v['newSourceRelativeNonpositiveFacingCellWallOccurrences']==0,
  'G5 zero novel strict self/cell x fixed-context / between-shell cell identity occurrences':all(v[x]==0 for x in ['newSourceRelativeselfStableCellPairOccurrences','newSourceRelativefixedContextStableCellPairOccurrences','newBetweenShellStableCellPairOccurrences']),
  'G6 B common parameter-square max actual source surface departure P95 <=.5mm and max <=2mm':v['pooledParametricDeviationMm']['P95']<=.5 and v['pooledParametricDeviationMm']['max']<=2,
  'G7 actual native consumer full vertex world exact, B whole silhouette IoU>=.995, source-visible mantle each >=.99 and foreground RGB MAE <=2/255':all(x['actualAllNativeConsumerWorldDigestsExact']and x['arms']['B']['wholeForegroundIoU']>=.995 and x['arms']['B']['foregroundUnionRGBMAE255']<=2 and all((not m['actualSourceOwnerQualified'])or m['actualIoU']>=.99 for m in x['arms']['B']['actualOwnerMask'].values())for x in rows)and all(k>=2 for k in nt.values())
 }
 out={'scope':'Prospective native fixed-grid paired-wall I-only triangulation. Original known-source identical fixed matched diagonal; A best rest-only option, B identical criterion minimax rest and two training native clip poses. Actual six different authored held native clips, not captured human motion. No added source P/W or geometry-fitting; source already has negative gap-facing cells/contact. Source-relative stable cell/wall and original fixed context-face identities, not exact changed triangle contact pair identities. Whole vertex shape identical but interior triangulated piecewise-linear surface may differ. Native image evidence is fixed ordinary material/pose/camera, not art or swept motion proof.','sourceSHA256':SH,'preregSHA256':S(D/'prereg.sha256'),'qualificationSHA256':S(D/'qualification.json'),'candidateReceiptSHA256':S(D/'candidate-receipt.json'),'geometryResultSHA256':S(D/'geometry-result.json'),'ordinaryCaptureReceiptSHA256':S(D/'held-render/receipt.json'),'heldGeometry':r,'actualImageCases':rows,'actualQualifiedOwnerViewCounts':nt,'actualNativeConsumerRoles':b['roles'],'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values())}
 (D/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print('Held aggregate',r,'\nGATES',gates,out['passed'],out['total'],'\nactual source consumer image',rows,flush=True)
