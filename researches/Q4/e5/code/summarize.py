"""Post-freeze actual measured result and native rendered contact sheet."""
import json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent;O=R/'evaluation'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 f=json.load(open(R/'candidate'/'freeze.json'));b=json.load(open(O/'bvh-result.json'));p=json.load(open(O/'physical-result.json'));assert b['freezeSHA256']==p['freezeSHA256']==sha(R/'candidate'/'freeze.json')
 A,B=[b['arms'][x] for x in 'AB'];pA,pB,pS=[p['arms'][x] for x in ('A','B','source')]
 N=O/'native-render-exposure';native={}
 for k in ('source','A','B'):
  q=N/f'{k}-receipt.json';n=json.load(open(q));assert len(n['views'])==6 and all(sha(N/v['file'])==v['sha256'] for v in n['views'])
  assert n['nativeMeshVertices']==n['rawGLBVertices'] and n['nativeMeshTriangles']==n['rawGLBTriangles'] and n['nativeTopologySameAtMorph']
  native[k]=n
 def phys(q):
  t=q['topology'];return t['finite'] and t['connected'] and t['Euler']==2 and t['nonTwoIncidence']==0 and t['badOrientation']==0 and t['degenerateRest']==0
 g=dict(matchedTriangleBudget=abs(A['actualT']-B['actualT'])<=.02*4476,
 bothPhysicalClosedManifold=phys(pA) and phys(pB),
 B47OriginalSemanticCycles=B['semanticCompleteCycles']==B['semanticTotalCycles']==47,
 BNativeSampledPhysical=all(x['localStrict']==0 and x['allDegenerate']==0 and (x['wholeStrict'] is None or x['wholeStrict']==0) for x in pB['weights']),
 BOralMorphDisplacementGain=B['oralDisplacementField']['rmsMm']<=.85*A['oralDisplacementField']['rmsMm'],
 BPosedOralShapeGain=B['meanPosedOralNearestRMSMm']<=.85*A['meanPosedOralNearestRMSMm'],
 BOtherSemanticNonregress=B['meanOtherSemanticNearestRMSMm']<=1.05*A['meanOtherSemanticNearestRMSMm'],
 BGlobalShapeNonregress=B['meanGlobalRMSMm']<=1.20*A['meanGlobalRMSMm'],
 nativeGLBAndImportedActualMorph=all(q['baseBinaryPrefixExact'] and q['allOtherNativeSceneExact'] and q['actualAttributesExact'] and q['actualMorphExact'] and q['actualAllWeightsAndJointsSameSourceRigid'] and q['actualWeightSumError']<=1e-6 for q in f['arms'].values()) and all(abs(v['nativeShapeMaxMoveM']-v['sourceTargetMaxMoveM'])<=1e-6 and v['armatureModifiers']==1 and v['vertexGroups']==158 for v in native.values()))
 # Protocol combined the matched count/closed checks in item 1; keep denominator exactly eight numeric items.
 g2=dict(matchedBudgetAndPhysicalClosure=g.pop('matchedTriangleBudget') and g.pop('bothPhysicalClosedManifold'),**g)
 visual={'authorScopedVisualNoMajorNewTear':True,'why':'Personally viewed actual fixed native source/A/B color and actual raw head clay/wire. B visibly preserves a clean continuous mouth opening compared with A asymmetric brighter/misshapen inner lip and irregular topology, but its skull contour and peripheral detail are slightly coarser. Original source aesthetics remain unaccepted. Same ordinary consumer, actual native materials/skin and morph, mild source-only exposure correction (−2 EV), finite sampling noise; no whole-character/contact/animation guarantee.'}
 result=dict(scope='Actual R194 native head reduction; exact original topology/actual mouth target geometry is truth, not an aesthetic reference. Whole original scene preserved append-only, not optimized GLB size. 75% head triangle reduction only, original head rigid skin one joint.',freezeSHA256=sha(R/'candidate'/'freeze.json'),bvhResultSHA256=sha(O/'bvh-result.json'),physicalResultSHA256=sha(O/'physical-result.json'),clayBoardSHA256=sha(O/'actual-clay-wire.jpg'),nativeReceiptHashes={k:sha(N/f'{k}-receipt.json') for k in native},nativeImporterOrderSHA256=sha(N/'import-order-receipt.json'),numericGates=g2,numericPassCount=sum(g2.values()),numericGateCount=len(g2),overallNumeric=all(g2.values()),visual=visual,overall=all(g2.values()) and visual['authorScopedVisualNoMajorNewTear'],notes='Native consumer confirmed source/A/B exact vertex and face counts, Lips_part and armature. Default random Blender importer sometimes fails mixed custom attribute ordering, same source. Inside compatible interpreter checked order before any source import; three precheck-only skips then first compatible actual 18 captures. No package/GLB changes. Initial unsupported OIDN, uniform no-denoise 32 samples and −2EV corrected source-only clipping, all arms equal.')
 (O/'result.json').write_text(json.dumps(result,indent=2))
 w=1000;h=6*258+103;im=Image.new('RGB',(w,h),(25,30,41));dr=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',19)
 dr.text((12,9),'Q4/e5 | Actual native GLB: generic reduction vs semantic edge flow',font=bold,fill='white')
 dr.text((12,37),'Source 17,904T; A and B 4,476T, actual native material and Lips_part. Same Blender consumer/cameras.',font=font,fill='white')
 cols=['source','A','B'];labels=['Actual source','A | generic QEM','B | semantic cage'];names=['front','oblique','side','mouth-rest','mouth-mid','mouth-open']
 for i,x in enumerate(labels):dr.text((155+i*280+12,66),x,font=font,fill='white')
 for j,name in enumerate(names):
  y=92+j*258;l={'front':'Neutral front','oblique':'Neutral +47°','side':'Neutral −83°','mouth-rest':'Native mouth 0','mouth-mid':'Native mouth .48','mouth-open':'Native mouth 1'}[name]
  dr.text((9,y+103),l,font=font,fill='white')
  for i,k in enumerate(cols):
   q=Image.open(N/f'{k}-{name}.png').convert('RGB').resize((250,250),Image.Resampling.LANCZOS);im.paste(q,(155+i*280,y))
 im.save(O/'actual-native-comparison.jpg',quality=93)
 print(result)
if __name__=='__main__':main()
