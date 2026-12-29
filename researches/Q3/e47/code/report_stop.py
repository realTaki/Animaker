"""Source qualification STOP report from already saved actual original source acquisition PNG/scalars; no new render/fit/held."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;Q=D/'observations';T=D/'truth-private'
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
lock=json.loads((Q/'lock.json').read_text());truth=json.loads((T/'truth.json').read_text())
assert sha(T/'truth.json')==lock['privateSourceTruthSHA'] and lock['eligibleCount']==0 and not (D/'frozen').exists()and not (D/'evaluated').exists()
n=380;board=Image.new('RGB',(3*(n+6)+16,75+2*(n+50)),'#edf1f6');d=ImageDraw.Draw(board);font=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s)
d.text((9,8),'Actual author source qualification STOP — fixed-root known native ahoge',font=font(22),fill='#263849')
ordered=sorted(truth,key=lambda k:truth[k]['actualSourceAuthoredChannel'])
header=['actual original neutral']+[truth[k]['actualSourceAuthoredChannel'] for k in ordered]
for j,x in enumerate(header):d.text((9+j*(n+6),43),x,font=font(17),fill='#263849')
for i,y in enumerate((0,90)):
 yy=75+i*(n+50);d.text((9,yy),f'{y:+d}° actual native source only',font=font(16),fill='#263849')
 for j,k in enumerate((None,*ordered)):
  fn=Q/(f'neutral-{y}.png'if k is None else f'{k}-{y}.png')
  if k is not None:
   a=lock['actualOpaqueObservations'][k]['actualTrainViews'][str(y)];assert sha(fn)==a['SHA']
   msg=f"root drift {truth[k]['actualOriginalRootDriftMM']:.2f} mm; "+('CROP CLIPPED'if a['foregroundBorderClipping']else'not clipped')
   d.text((9+j*(n+6),yy+22),msg,font=font(15),fill='#a22831')
  im=Image.open(fn).convert('RGB');board.paste(im.resize((n,n),Image.Resampling.LANCZOS),(9+j*(n+6),yy+46))
board.save(D/'actual-source-qualification-stop-board.jpg',quality=93)
cases={}
for k,v in truth.items():
 row=lock['actualOpaqueObservations'][k];clips=[y for y,q in row['actualTrainViews'].items()if q['foregroundBorderClipping']]
 cases[k]={'actualSourceAuthoredChannel':v['actualSourceAuthoredChannel'],'originalSourceRootDriftMM':v['actualOriginalRootDriftMM'],'originalSourceNativeMaxMotionMM':v['actualSourceNativeMaxMotionMM'],'actualSourceNativeTargetPSHA':v['actualSourceNativeTargetPSHA'],'actualSourceDeltaSHA':v['actualSourceNativeDeltaSHA'],'actualTrainViews':row['actualTrainViews'],'fixedRootMotionGate':v['actualOriginalRootDriftMM']<=2,'motionGate':v['actualSourceNativeMaxMotionMM']>=1,'cropGate':not clips,'actualClippedViews':clips,'actualSourceQualified':False}
out={'actualSourceQualificationStop':True,'actualEligibleCount':0,'actualOriginalSourceTargetCount':2,'actualSourceObservationLockSHA':sha(Q/'lock.json'),'actualPrivateSourceTruthSHA':sha(T/'truth.json'),'originalProtocolSHA':sha(D/'protocol.md'),'sourceProperOriginalShapeStateEvidence':cases,'A_BCandidateFitNotExecuted':True,'heldOriginalTargetImagesNotAcquired':True,'actualSourceOnlyBoardSHA':sha(D/'actual-source-qualification-stop-board.jpg'),'scope':'Both original actual author endpoints failed locked fixed-root source eligibility; long also actual crop. Source qualification negative/precondition failure only, no method/fit/held verdict or hidden root normalization.'}
(D/'qualification-stop.json').write_text(json.dumps(out,indent=2)+'\n');print('source STOP SHA',sha(D/'qualification-stop.json'),'board',out['actualSourceOnlyBoardSHA'])
