"""Summarize actual frozen geometry and standard Loader readback. No refit."""
import hashlib,json,statistics as st
from pathlib import Path
import numpy as np
from glb_io import GLB
D=Path(__file__).resolve().parent
import os
base=Path(os.environ['E4_BASE_GLB'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
o=json.loads((D/'observations.json').read_text());f=json.loads((D/'fit-receipt.json').read_text());p=json.loads((D/'raster-receipt.json').read_text());g=GLB(base)
out={'scope':'actual role-specific generated target vs explicit conventional generic brow-only physical control, source drift, fixed real asset; no 3D truth, whole emotion, new-view expression target or artistic release','protocolSHA':sha(D/'protocol.md'),'sourceAnchorSHA':o['sourceSha256'],'targetSheetSHA':o['sheetSha256'],'observationsSHA':sha(D/'observations.json'),'baselineGLBSHA':sha(base),'fitReceiptSHA':sha(D/'fit-receipt.json'),'rasterReceiptSHA':sha(D/'raster-receipt.json'),'registeredStableRMSPx':[min(x['stableRmsPx'] for x in o['panels']),max(x['stableRmsPx'] for x in o['panels'])],'independentSkullEdgeMAEPx':[min(x['foreheadEdgeMAEPx'] for x in o['panels']),max(x['foreheadEdgeMAEPx'] for x in o['panels'])],'manualSourceOnlyEyeMouth':{x['id']:{'eyeGapRegisteredPx':x['eyeGapRegisteredPx'],'mouthGapRegisteredPx':x['mouthGapRegisteredPx']} for x in o['panels']},'arms':{},'sourceNeutralEyeMouth':[o['neutralEyeGapPx'],o['neutralMouthGapPx']],'oldFacePairs':[len(z['crossPairs']['196']) for z in f['baseAudit']],'positionResidualMinMm':[z['frontmostSkinVertexDepthResidualMm'][0] for z in f['baseAudit']],'quarterKnotFallback':f['quarterKnots']}
for a,A in f['arms'].items():
 h=GLB(D/(a+'.glb'));assert h.b[:g.old]==g.b;assert h.j['nodes']==g.j['nodes'];assert h.j['materials']==g.j['materials'];assert h.j['skins']==g.j['skins'];assert h.j['animations'][:29]==g.j['animations']
 for i,m in enumerate(g.j['meshes']):
  if i in [1,2]:
   for key,value in m['primitives'][0].items():assert h.j['meshes'][i]['primitives'][0][key]==value
  else:assert h.j['meshes'][i]==m
 rec=json.loads((D/f'{a}-actual.png.json').read_text());assert rec['sha']==A['sha256']
 neutralErr=max(float(np.max(np.abs(np.asarray(P)-g.world(56 if '1' in n else 57)))) for n,P in rec['worldAtNeutral'])
 assert neutralErr<2e-6
 # Independent check of actual browser Mixer against stored decoded world
 # centers & one-hot expected quarter weights. Peak time .5; return .5→1.
 checks=0;werr=0;xyzerr=0
 for s in rec['motionSamples']:
  k=next(i for i,r in enumerate(o['panels']) if r['id']==s['id']);t=s['t'];q=t*2 if t<=.5 else (1-t)*2
  # The return is linear from full target to base rather than traversing
  # reverse quarter knots; this is reported and separately audited below.
  expected=np.zeros(36)
  if t<=.5:
   if q>0:
    j=min(int(np.ceil(q*4))-1,3);p0=j/4;f1=(q-p0)/.25
    if j>0:expected[k*4+j-1]=1-f1
    expected[k*4+j]=f1
  elif q>0:expected[k*4+3]=q
  for i,(n,P) in enumerate(s['worldCenters']):
   b=56 if n.endswith('_1') else 57;pr=h.prim(b);v=h.arr(pr['attributes']['POSITION']).astype(float)
   for z,w in enumerate(expected):
    if w:v+=w*h.arr(pr['targets'][z]['POSITION']).astype(float)
   xyzerr=max(xyzerr,float(np.max(np.abs(h.world(b,v)[[1,67,133]]-np.asarray(P)))))
   werr=max(werr,float(np.max(np.abs(expected-np.asarray(s['weight'][i])))))
   checks+=1
 rr=A['rows'];fit=[z for r in rr for e in r['eyes'] for z in e['fitErrorsPx']];held=[z for r in rr for e in r['eyes'] for z in e['heldErrorsPx']];nz=[c for r in rr for e in r['eyes'] for c in e['checks'] if c['q']>0]
 out['arms'][a]={'actualGLBSHA':A['sha256'],'allOriginalBinAndNodeSkinMaterialAnimationsExact':True,'unchangedOriginalMeshDefinitionsExceptAppendedBrowTargets':True,'morphTargetsPerBrow':A['morphTargetsPerBrow'],'actualOldClips':len(g.j['animations']),'addedClips':len(A['newClipNames']),'actualMixerPoseChecks':checks,'actualMixerMaxWeightError':werr,'actualMixerWorldCenterErrorM':xyzerr,'neutralWorldPMaxErrorM':neutralErr,'fitPointCount':len(fit),'fitMeanPx':st.mean(fit),'heldPointCount':len(held),'heldMeanPx':st.mean(held),'heldMedianPx':st.median(held),'perExpressionHeldMeanPx':{r['id']:st.mean([z for e in r['eyes'] for z in e['heldErrorsPx']]) for r in rr},'perEyeControlAtBound':sum(any(z<.999999999 for z in e['factor']) for p0 in f['control'][a] for e in p0),'newFaceCrossRows':sum(bool(c['newCrossPairs'].get('196')) for c in nz),'nonzeroRisingPathEyeRows':len(nz),'maxNewFacePairs':max(len(c['newCrossPairs'].get('196',[])) for c in nz),'maxNewNonFacePairs':max(sum(len(v) for k,v in c['newCrossPairs'].items() if k!='196') for c in nz),'shapeOrSelfFailureRows':sum(bool(c['shapeFailures'] or c['selfPairs']) for c in nz),'minGeometricFaceNormalDot':min(c['minNormalDot'] for c in nz),'physicalGatePass':not any(c['shapeFailures'] or c['selfPairs'] or c['newCrossPairs'] for c in nz)}
out['neutralOrdinaryRGBChangedPx']=p['neutralChangedPixels'];out['neutralOrdinaryRGBMaxChannelDiff']=p['neutralMaxChannelDifference'];out['actualFigures']={'comparison':p['actualComparisonSha256'],'heldOblique':p['actualHeldObliqueSha256'],'sourceAnnotations':sha(D/'source-annotations.jpg')};pre=json.loads((D/'linear-path-precheck.json').read_text());out['linearAuthoringPathNewFaceRows']=[sum(bool(x['newFaceCross']) for x in pre['rows']),len(pre['rows'])];out['scopeReturn']='Existing exported clips return direct full-morph→neutral linear; decoded rising quarter paths and original Float64 authoring single-linear paths fail. The latter is the same return trajectory in reverse up to Float32 roundoff; no claim decoded complete return collision gate. Every decoded actual Mixer pose sampled for weights and center coordinates, not return collisions. No release.'
(D/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print(json.dumps(out,indent=2))
