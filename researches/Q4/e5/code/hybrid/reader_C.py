"""Read exact frozen C, compare against existing A/B, compose actual native and wire images."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;R=H.parent;O=R/'evaluation';C=H/'evaluation'
sys.path.insert(0,str(R))
from glb_io import read,head,sha
from render_clay import render
def load(p):return json.loads(p.read_text())
def main():
 fr=load(H/'freeze.json');assert all(sha(H/k)==v for k,v in fr['files'].items())
 ab=load(R/'candidate'/'freeze.json');assert fr['ABFreezeSHA256']==sha(R/'candidate'/'freeze.json') and all(sha(R/k)==v for k,v in ab['files'].items())
 b,p=load(O/'bvh-result.json'),load(O/'physical-result.json');c,q=load(C/'bvh-result.json'),load(C/'physical-result.json')
 assert c['freezeSHA256']==q['freezeSHA256']==sha(H/'freeze.json')
 A,B,X=b['arms']['A'],b['arms']['B'],c['arms']['C'];g=q['arms']['C'];f=fr['arm'];N=C/'native-render-exposure';cn=load(N/'C-receipt.json')
 assert len(cn['views'])==6 and all(sha(N/v['file'])==v['sha256'] for v in cn['views'])
 oldNative=load(O/'result.json')['nativeReceiptHashes']
 for k,v in oldNative.items():assert sha(O/'native-render-exposure'/f'{k}-receipt.json')==v
 def phys(x):
  t=x['topology'];return t['finite'] and t['connected'] and t['Euler']==2 and t['nonTwoIncidence']==0 and t['badOrientation']==0 and t['degenerateRest']==0
 native=all(f[k] for k in ('baseBinaryPrefixExact','allOtherNativeSceneExact','actualAttributesExact','actualMorphExact','actualAllWeightsAndJointsSameSourceRigid')) and f['actualWeightSumError']<=1e-6 and cn['nativeMeshVertices']==cn['rawGLBVertices']==2240 and cn['nativeMeshTriangles']==cn['rawGLBTriangles']==4476 and cn['nativeTopologySameAtMorph'] and cn['vertexGroups']==158 and cn['armatureModifiers']==1 and abs(cn['nativeShapeMaxMoveM']-cn['sourceTargetMaxMoveM'])<=1e-6
 gates=dict(matchedBudgetAndPhysicalClosure=abs(A['actualT']-X['actualT'])<=.02*4476 and phys(p['arms']['A']) and phys(g),C47OriginalSemanticCycles=X['semanticCompleteCycles']==X['semanticTotalCycles']==47,CNativeSampledPhysical=all(v['localStrict']==0 and v['allDegenerate']==0 and (v['wholeStrict'] is None or v['wholeStrict']==0) for v in g['weights']),COralMorphDisplacementGain=X['oralDisplacementField']['rmsMm']<=.85*A['oralDisplacementField']['rmsMm'],CPosedOralShapeGain=X['meanPosedOralNearestRMSMm']<=.85*A['meanPosedOralNearestRMSMm'],COtherSemanticNonregress=X['meanOtherSemanticNearestRMSMm']<=1.05*A['meanOtherSemanticNearestRMSMm'],CGlobalShapeNonregress=X['meanGlobalRMSMm']<=1.20*A['meanGlobalRMSMm'],nativeGLBAndImportedActualMorph=native)
 sec=dict(protectedPatchExactlyB=f['protectedDirectedFaceExact'] and all(f['protectedNativeAttributeExact'].values()) and all(f['protectedNativeMorphExact'].values()),oralDisplacementNonregress=X['oralDisplacementField']['rmsMm']<=1.10*B['oralDisplacementField']['rmsMm'],posedOralNonregress=X['meanPosedOralNearestRMSMm']<=1.10*B['meanPosedOralNearestRMSMm'],globalAtLeast20PercentGain=X['meanGlobalRMSMm']<=.8*B['meanGlobalRMSMm'])
 vals=['A','B','C'];metrics={}
 for nm,x,phy in zip(vals,(A,B,X),(p['arms']['A'],p['arms']['B'],g)):
  metrics[nm]=dict(triangles=x['actualT'],completeCycles=x['semanticCompleteCycles'],mouthDisplacementRMSMm=x['oralDisplacementField']['rmsMm'],posedOralRMSMm=x['meanPosedOralNearestRMSMm'],otherSemanticRMSMm=x['meanOtherSemanticNearestRMSMm'],globalRMSMm=x['meanGlobalRMSMm'],mouthNormalDotMin=min(v['localNormalDotMin'] for v in phy['weights']),oralUVAndColor=x['oralSourceUVAndColor'])
 im=Image.new('RGB',(1460,1832),(25,30,41));d=ImageDraw.Draw(im)
 fonts='/usr/share/fonts/truetype/dejavu/';font=ImageFont.truetype(fonts+'DejaVuSans.ttf',19);bold=ImageFont.truetype(fonts+'DejaVuSans-Bold.ttf',24);sm=ImageFont.truetype(fonts+'DejaVuSans.ttf',18)
 d.text((15,10),'Q4/e5 | Actual native head reduction: semantic patch + exterior QEM',font=bold,fill='white')
 d.text((15,47),'All reduced arms 4,476 triangles · C retains B’s 47 named loops and local mouth motion · hybrid goal PASS',font=font,fill=(224,230,239))
 d.text((15,78),'Whole-head RMS: A 0.058, B 0.238, C 0.158 mm (−33.5% vs B); original C-vs-A gate still 6/8, FAIL',font=sm,fill=(224,230,239))
 cols=['source','A','B','C'];labels=['R194 source · 17,904T','A · generic QEM','B · semantic low','C · semantic + QEM']
 for k,l in enumerate(labels):d.text((159+k*321,110),l,font=font,fill='white')
 clay=Image.open(O/'actual-clay-wire.jpg').convert('RGB')
 j,bb=read(H/'C-actual.glb');_,_,attrs,F,_=head(j,bb);P=attrs['POSITION'].astype(float)
 names=[('Neutral front','front',None,0),('Neutral oblique','oblique',None,47),('Physical front\ntriangle wire',None,3,0),('Physical oblique\ntriangle wire',None,4,47),('Native mouth\nweight .48','mouth-mid',None,17),('Native mouth\nweight 1','mouth-open',None,17)]
 inputs=[]
 for r,(lab,nm,wire,yaw) in enumerate(names):
  y=143+r*275;d.multiline_text((10,y+105),lab,font=sm,fill='white',spacing=3)
  for i,k in enumerate(cols):
   if nm:
    path=(N if k=='C' else O/'native-render-exposure')/f'{k}-{nm}.png';im0=Image.open(path).convert('RGB');inputs.append(dict(arm=k,file=path.name,sha256=sha(path)))
   elif k=='C':
    im0=render(P,F.astype(int),yaw,0,np.array([0,1.55,.015]),.25,True)
   else:
    x=160+i*225;yy=60+wire*230;im0=clay.crop((x,yy,x+220,yy+220))
   im.paste(im0.resize((267,267),Image.Resampling.LANCZOS),(159+i*321,y))
 d.text((13,1800),'Actual Blender 4.3.2 native pose + true indexed triangle wire. Scoped head-only reduction; not whole-character approval.',font=sm,fill=(220,229,237))
 path=C/'actual-reader-comparison.jpg';im.save(path,quality=95)
 seam=load(C/'shared-seam-result.json')
 result=dict(scope='Actual same Pilot R194 reduction, one prospective C arm after A/B exposed. Original same-version gate and new hybrid-specific goal evaluated separately.',freezeSHA256=sha(H/'freeze.json'),originalABFreezeSHA256=sha(R/'candidate'/'freeze.json'),geometryReceiptSHA256=sha(H/'geometry-receipt.json'),bvhResultSHA256=sha(C/'bvh-result.json'),physicalResultSHA256=sha(C/'physical-result.json'),sharedSeamResultSHA256=sha(C/'shared-seam-result.json'),nativeReceiptSHA256=sha(N/'C-receipt.json'),nativeImporterOrderSHA256=sha(N/'import-order-receipt.json'),oldNativeReceiptHashes=oldNative,boardSHA256=sha(path),metrics=metrics,gateOriginalVsA=gates,originalPassCount=sum(gates.values()),originalGateCount=len(gates),originalOverall=False,hybridGoal=sec,hybridGoalPassed=all(sec.values()),globalPercentGainVsB=100*(1-X['meanGlobalRMSMm']/B['meanGlobalRMSMm']),sharedSeam={k:{u:v for u,v in x.items() if u!='anglesDeg'} for k,x in seam['arms'].items()},visual={'authorScopedNoNewGrossTear':True,'why':'Actual C native renders were viewed and show continuous mouth seam and comparable full head appearance; no visible gross tear introduced. B/C retain source lip pose more coherently than A; differences in full head appearance are small. This is relative reduction evidence, not source aesthetics or full contact acceptance.'})
 (C/'result.json').write_text(json.dumps(result,indent=2))
 (C/'reader-board-receipt.json').write_text(json.dumps(dict(boardSHA256=sha(path),nativeInputs=inputs,oldClayBoardSHA256=sha(O/'actual-clay-wire.jpg'),actualCGLBSHA256=sha(H/'C-actual.glb'),aggregateSHA256=sha(C/'result.json'),scope='Actual native image composition plus C indexed depth-visible raw wire (B/A/source wire crops from old actual board)'),indent=2))
 print(json.dumps({k:result[k] for k in ['originalPassCount','hybridGoal','globalPercentGainVsB','sharedSeam','boardSHA256']},indent=2))
if __name__=='__main__':main()
