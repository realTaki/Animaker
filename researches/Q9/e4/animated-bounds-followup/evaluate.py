"""Summarize exact fixed actual rendered images/pose bound quality and separate warm timing.
Reads renderer output once, no geometry fit or new render."""
from pathlib import Path
import hashlib,json,statistics as st
import numpy as np
D=Path(__file__).parent;sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
q=json.load(open(D/'qualification.json'));s=json.load(open(D/'actual-board.json'));c=json.load(open(D/'config.json'))
assert s['screenshotSHA256']==sha(D/'actual-board.png')
assert s['inputSHA256']=={k:v['sha256'] for k,v in q['sources'].items()}
for l in (D/'full-prereg.sha256').read_text().splitlines():
 h,p=l.split(maxsplit=1);assert sha(D/p.strip())==h
rows={}
def med(a):return float(st.median(a))
def quant(a,p):return float(np.percentile(a,p))
for role,z in s['roles'].items():
 native=z['native'];raw=q['sources'][role];assert native['nativeSkinnedMeshes']==raw['actualSkinnedPrimitiveRows'] and native['nativeV']==raw['actualPhysicalRenderVertices'] and native['nativeT']==raw['actualIndexedTriangles']
 assert native['actualDJointBoxes']==raw['actualWeightedBoneBoxes']
 ref={a['case']:a for a in z['quality']['B']};prefix=['A','B','C','D'];out={}
 for arm in prefix:
  v=z['quality'][arm];assert len(v)==len(ref)
  assert [a['case']for a in v]==list(ref)
  poseok=all(a['actualPoseBounds']['actualPoseWorldFloat32SHA256']==ref[a['case']]['actualPoseBounds']['actualPoseWorldFloat32SHA256'] for a in v)
  anchorok=all(a['anchor']==ref[a['case']]['anchor'] for a in v);assert anchorok
  img=[a.get('vsNoCull',{'differentPixels':0,'missingReferenceForeground':0,'maxChannelDelta':0,'MAE':0,'extraForeground':0})for a in v]
  q0={'allActualPoseWorldPositionHashesExactVsB':bool(poseok),'allActualCameraAnchorExactVsB':bool(anchorok),'actualFrames':len(v),'actualAllPixelsEqualVsNoCull':all(a['differentPixels']==0 for a in img),'actualPixelMismatchFrames':sum(a['differentPixels']>0 for a in img),'actualTotalDifferentPixels':sum(a['differentPixels']for a in img),'actualTotalMissingReferenceForeground':sum(a['missingReferenceForeground']for a in img),'actualMaxRGBADelta':max(a['maxChannelDelta']for a in img),'actualSphereOmissionFrames':sum(a['actualPoseBounds']['actualOutsideSphereVertices']>0 for a in v),'actualMaxOutsideSphereM':max(a['actualPoseBounds']['actualMaxOutsideSphereM']for a in v),'actualOutsideSphereVertexOccurrences':sum(a['actualPoseBounds']['actualOutsideSphereVertices']for a in v),'actualAllNativeSkinVVerified':all(a['actualPoseBounds']['actualV']==native['nativeV']for a in v),'actualSphereCountPerCase':[a['actualPoseBounds']['actualSphereMeshes']for a in v],'actualTotalActiveMorphMeshOccurrences':sum(a['activeMorphMeshes']for a in v),'actualDExactFallbackMorphMeshOccurrences':sum(a['boundModes'].get('active native morph',0)for a in v),'actualOtherFallbackModes':sorted(set(k for a in v for k in a['boundModes'] if k not in ['conservative-joint-box','active native morph']))}
  timed=[a for rr in z['timed']for a in rr['arms'][arm]]
  assert len(timed)==2*len(v)
  met={}
  for m in ('poseMs','boundUpdateMs','renderMs','totalMs','drawCalls','drawTriangles'):
   d=[a[m]for a in timed];met[m]={'median':med(d),'p95':quant(d,95),'mean':float(np.mean(d))}
  out[arm]={'quality':q0,'actualTimedFrames':len(timed),'timing':met,'caseQuality':[{'case':a['case'],'vsNoCull':a.get('vsNoCull'),'poseBounds':a['actualPoseBounds'],'activeMorphMeshes':a['activeMorphMeshes'],'boundModes':a['boundModes'],'qualityDrawCalls':a['drawCalls']}for a in v]}
 b=out['B']['timing']['totalMs']['median'];cc=out['C']['timing']['totalMs']['median'];dd=out['D']['timing']['totalMs']['median'];bc=out['C']['timing']['boundUpdateMs']['median'];bd=out['D']['timing']['boundUpdateMs']['median'];prep=native['actualDPrepareMs']
 rows[role]={'actualNativeMetadata':{k:v for k,v in native.items()if k!='actualRoles'},'arms':out,'actualDVsCMedianBoundUpdateSpeedup':bc/bd if bd else None,'actualMedianDTotalRelativeToB':dd/b if b else None,'actualMedianDTotalRelativeToC':dd/cc if cc else None,'actualApproxWarmCrossoverFramesDVsB':prep/(b-dd)if b>dd else None,'actualApproxWarmCrossoverFramesDVsC':prep/(cc-dd)if cc>dd else None,'DUpdate2xGate':bd<=.5*bc,'DTotalNoSlowerThanB':dd<=b}
safety={'C_allActualPixelsExactVsB':all(r['arms']['C']['quality']['actualAllPixelsEqualVsNoCull']for r in rows.values()),'D_allActualPixelsExactVsB':all(r['arms']['D']['quality']['actualAllPixelsEqualVsNoCull']for r in rows.values()),'allActualNativePoseWorldPositionsExact':all(v['quality']['allActualPoseWorldPositionHashesExactVsB']and v['quality']['actualAllNativeSkinVVerified'] for r in rows.values()for v in r['arms'].values()),'C_allActualPosedVertexBoundsEnclose':all(r['arms']['C']['quality']['actualMaxOutsideSphereM']<=1e-6 and all(x==r['actualNativeMetadata']['nativeSkinnedMeshes'] for x in r['arms']['C']['quality']['actualSphereCountPerCase'])for r in rows.values()),'D_allActualPosedVertexBoundsEnclose':all(r['arms']['D']['quality']['actualMaxOutsideSphereM']<=1e-6 and all(x==r['actualNativeMetadata']['nativeSkinnedMeshes']for x in r['arms']['D']['quality']['actualSphereCountPerCase']) for r in rows.values()),'D_ActualNativeMorphFallbackExercised':sum(r['arms']['D']['quality']['actualDExactFallbackMorphMeshOccurrences']for r in rows.values())>0}
out={'scope':'Actual fixed native role sources and ordinary Three r179 rendering. B no-cull reference for pixel visibility, not artistic truth. All actual native world Float32 pose digests, every posed local vertex containment and actual native morph fallback tested at14 fixed source clip times. Warm two repeats per role, fixed order, viewport256px, rendering and gl.finish separated from untimed pixel/pose checks. No new geometry.','actualPreregSHA256':sha(D/'full-prereg.sha256'),'actualSourceMetadataSHA256':sha(D/'qualification.json'),'actualRendererReceiptSHA256':sha(D/'actual-board.json'),'actualBoardSHA256':sha(D/'actual-board.png'),'actualCaptureWallSeconds':s['wallSeconds'],'backend':s['backend'],'webGL':s['webGL'],'safety':safety,'actualSafetyPassed':sum(safety.values()),'actualSafetyTotal':len(safety),'actualSafetyPass':all(safety.values()),'roles':rows}
(D/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print('Safety',safety)
for role,r in rows.items():
 print(role,'prep',r['actualNativeMetadata']['actualDPrepareMs'],'D vs C bounds speedup',r['actualDVsCMedianBoundUpdateSpeedup'],'D/B total',r['actualMedianDTotalRelativeToB'],'D/C total',r['actualMedianDTotalRelativeToC'])
 for k,a in r['arms'].items():
  x=a['quality'];t=a['timing'];print(k,'pixels mismatch frames',x['actualPixelMismatchFrames'],'missing',x['actualTotalMissingReferenceForeground'],'bounds outside',x['actualOutsideSphereVertexOccurrences'],x['actualMaxOutsideSphereM'],'pose exact',x['allActualPoseWorldPositionHashesExactVsB'],'morph fallback',x['actualDExactFallbackMorphMeshOccurrences'],'timing med bounds/render/total',t['boundUpdateMs']['median'],t['renderMs']['median'],t['totalMs']['median'],'draws',t['drawCalls']['median'])
