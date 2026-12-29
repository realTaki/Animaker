"""Fixed evaluator only after proxy freeze, original Q5/e1 decision functions."""
from pathlib import Path
import sys,json,resource,time,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
D=Path(__file__).resolve().parent;E1=D/'source-staging/original-e1';sys.path.insert(0,str(E1))
from evaluate import side_decision,decision
from fit import C,W,sha,write,fullmask,centroid
from source_capture import camera
from fit_extension import context_depth
METHODS=('A0','A1','B')
def flag(q):return q.startswith('conflict')
def absq(q):return q=='abstain'
def summarize(rows,method):
 d=[r['decisions'][method]for r in rows];pred=sum(flag(v)for v in d);ab=sum(absq(v)for v in d);n=len(d)
 return {'n':n,'flags':pred,'abstain':ab,'coverage':(n-ab)/n if n else None,'flagRate':pred/n if n else None,'flagRateDecided':pred/(n-ab)if n>ab else None}
def main():
 subprocess.run(['sha256sum','-c','run-lock.sha256'],cwd=D,check=True)
 st=time.monotonic();p=D/'prepared';q=D/'eval-only';c=D/'candidate';rec=json.loads((p/'receipt.json').read_text());qc=json.loads((D/'qualification.json').read_text())
 fr=json.loads((c/'freeze.json').read_text());assert fr['runLockSHA']==sha(D/'run-lock.sha256')and fr['candidateSHA']==sha(c/'candidates.json')and fr['sourceQualificationSHA']==sha(D/'qualification.json')and fr['fitReadNoAIOrHeldSourceLabelPacket']and fr['sourceCueGeometryNeverOpenedByFit']
 cand=json.loads((c/'candidates.json').read_text());assert cand['sourcePreparedReceiptSHA']==sha(p/'receipt.json')and cand['actualContextSHA']==rec['coarseContextSHA']and cand['sourceNoGeneratedOrHeldDataUsed']
 tr=json.loads((q/'truth-ledger.json').read_text());assert qc['sourceTrueConflictLabelsSealedPreFit']==sha(q/'truth-ledger.json')and tr['sourceObservationLabelPacketSHA']==sha(q/'frozen-source-observation-labels.npz')
 dat=np.load(q/'frozen-source-observation-labels.npz',allow_pickle=False);native=dat['native320'];ai=dat['generated320'];assert native.shape==ai.shape==(6,320,320)
 cfg0=rec['nativeSourceFitCameras'][0];co=np.load(p/'coarse-noncue-context.npz',allow_pickle=False);assert sha(p/'coarse-noncue-context.npz')==rec['coarseContextSHA']
 truth={(z['view'],z['cue']):z for z in tr['rows']};rows=[];predicted={}
 for i,y in enumerate((0,45,90,-45,-90,180),1):
  cam=camera(y,0,cfg0['target'],cfg0['scale']);d=context_depth(co['P'],co['I'],cam)
  for k in (3,4):
   r=cand['rows'][str(k)];x=r['x'];m=fullmask(x,cam,d);s=fullmask(x,cam,d,-C['depth_margin_m']);po=fullmask(x,cam,d,C['depth_margin_m']);assert (s<=m).all()and(m<=po).all()
   predicted[i,k]=(m,s,po)
   for kind,lab in [('native',native[i-1]),('generated',ai[i-1])]:
    if i==1 and kind=='native':continue # original native front is fit anchor, never held native control
    obs=lab==k;v=truth[i,k];dec={'A0':side_decision(obs,r['front_side'],cam,False),'A1':side_decision(obs,r['front_side'],cam,True),'B':decision(obs,m,s,po)}
    un=int((obs|m).sum());z={'kind':kind,'view':i,'yaw':y,'cue':k,'diagnosticAnchorAngle':bool(i==1),'truth':'negative'if kind=='native'else v['truth'],'actualOppositeSideSwap':bool(kind=='generated'and v['oppositeSideSwap']),'observedPixels320':int(obs.sum()),'expectedPixels320':int(m.sum()),'strictPixels320':int(s.sum()),'possiblePixels320':int(po.sum()),'actualVisibleCentroidErrorPx':float(np.linalg.norm(centroid(obs)-centroid(m)))if obs.any()and m.any()else None,'actualVisibleIoU':int((obs&m).sum())/un if un else None,'decisions':dec}
    if kind=='generated':z['sourceTruthReceiptRow']=v
    rows.append(z)
 native_rows=[r for r in rows if r['kind']=='native'];grows=[r for r in rows if r['kind']=='generated' and not r['diagnosticAnchorAngle']];arows=[r for r in rows if r['kind']=='generated'and r['diagnosticAnchorAngle']]
 assert len(native_rows)==10 and len(grows)==10 and len(arows)==2
 pos=[r for r in grows if r['truth']=='positive'];neg=[r for r in grows if r['truth']=='negative'];unknown=[r for r in grows if r['truth']=='unknown'];opp=[r for r in pos if r['actualOppositeSideSwap']]
 assert len(pos)==qc['primaryGeneratedPositiveCount']and len(opp)==qc['primaryOppositeSwapCount']and len(neg)==qc['primaryGeneratedNegativeCount']
 ns={};ps={};aps={}
 for m in METHODS:
  nu=summarize(native_rows,m);nu['falseConflicts']=nu['flags'];nu['falseConflictRateAll']=nu['flagRate'];nu['falseConflictRateDecided']=nu['flagRateDecided'];ns[m]=nu
  pp=summarize(pos,m);nn=summarize(neg,m);uo=summarize(unknown,m);ss=summarize(opp,m);kk=summarize(pos+neg,m)
  ps[m]={'sensitivityAllKnownPositive':pp['flagRate'],'knownPositiveDecisionCoverage':pp['coverage'],'truePositiveFlags':pp['flags'],'knownPositiveN':len(pos),'falseNegativeOrAbstain':len(pos)-pp['flags'],'knownPositiveAbstentions':pp['abstain'],'oppositeSwapFlags':ss['flags'],'oppositeSwapN':len(opp),'sameSheetKnownNegativeCount':len(neg),'sameSheetFalsePositiveRate':nn['flagRate'],'sameSheetPrecision':pp['flags']/(pp['flags']+nn['flags']) if len(pos)and len(neg)and (pp['flags']+nn['flags'])else None,'knownTruthCoverage':kk['coverage'],'unknownCount':len(unknown),'unknownFlagCount':uo['flags'],'unknownAbstentions':uo['abstain'],'unknownsNotScored':True}
  aps[m]=summarize(arows,m)
 visible=[r for r in native_rows if r['observedPixels320']>=C['min_visible_pixels']];est=[r for r in native_rows if r['expectedPixels320']>=C['min_visible_pixels']];both=[r for r in visible if r['expectedPixels320']>=C['min_visible_pixels']];cent=[r['actualVisibleCentroidErrorPx']for r in both if r['actualVisibleCentroidErrorPx']is not None]
 loc={'nativeTrueVisible':len(visible),'nativePredictedVisible':len(est),'nativeBothVisible':len(both),'nativeVisibilityRecall':len(both)/len(visible) if visible else None,'nativeVisibilityPrecision':len(both)/len(est)if est else None,'nativeMedianCommonVisibleCentroidPx':float(np.median(cent))if cent else None,'nativeMeanUnionIoU':float(np.mean([r['actualVisibleIoU']for r in native_rows if r['actualVisibleIoU']is not None]))}
 B=ns['B'];A=ns['A1'];pb=ps['B'];pa=ps['A1']
 gates={'nativeAbsoluteFalseConflict':B['falseConflictRateAll']<=C['absolute_false_conflict_max'],'nativeRelativeVsA1':B['falseConflicts']<=A['falseConflicts']*(1-C['relative_false_conflict_reduction'])if A['falseConflicts']else B['falseConflicts']==0,'nativeCoverage':B['coverage']>=C['coverage_min'],'nativeLocalization':bool(cent and loc['nativeMedianCommonVisibleCentroidPx']<=C['reprojection_centroid_gate_px']),'positiveSensitivity':pb['sensitivityAllKnownPositive']>=.60,'positiveNoninferiorA1':pb['sensitivityAllKnownPositive']>=pa['sensitivityAllKnownPositive'],'allActualOppositeSwapsFlagged':pb['oppositeSwapFlags']==pb['oppositeSwapN'],'positiveCoverage':pb['knownPositiveDecisionCoverage']>=.70}
 gates={k:bool(v)for k,v in gates.items()}
 # Genuine source-render/native label overlay and original generated sheet with actual proxy contours. No invented targets.
 source=D/'source-staging';aiRGB=np.asarray(Image.open(source/'original-e12/ai-color-sheet.png').convert('RGB'));origRGB=np.asarray(Image.open(source/'original-e11/native-train-sheet.png').convert('RGB'))
 out=D/'evaluated';out.mkdir(exist_ok=False)
 N=260;panelw=270;H=3*(N+32)+70;board=Image.new('RGB',(5*panelw,H),'#eef2f7');dr=ImageDraw.Draw(board);font=lambda z:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',z)
 dr.text((8,5),'Q5/e1 real GirlA semantic conflicts | five original AI panels, known-source cue IDs and frozen proxy',font=font(18),fill='#152a40')
 dr.text((8,31),'Top: actual native cue owners. Middle: actual existing AI palette. Bottom: same AI + projected cue contours (cyan=3, magenta=4)',font=font(13),fill='#152a40')
 for i in range(2,7):
  b=i-1;y,x=divmod(b,3);orig=np.asarray(Image.fromarray(origRGB[y*512:(y+1)*512,x*512:(x+1)*512]).resize((320,320))).copy();gen=np.asarray(Image.fromarray(aiRGB[y*512:(y+1)*512,x*512:(x+1)*512]).resize((320,320))).copy();ov=gen.copy()
  for k,col in [(3,np.array([44,160,44])),(4,np.array([188,189,34]))]:
   m=native[b]==k;orig[m]=col
  for k,col in [(3,np.array([0,235,255])),(4,np.array([237,28,150]))]:
   m=predicted[i,k][0];edge=m&~binary_erosion(m);ov[edge]=col
  v=[r for r in grows if r['view']==i];lab=' '.join(f'{r["cue"]}:{r["truth"][:3]}/{r["decisions"]["B"].split("_")[0]}' for r in v)
  x0=(i-2)*panelw;dr.text((x0+6,60),f'{v[0]["yaw"]:+}°  {lab}',font=font(12),fill='#152a40')
  for j,pix in enumerate((orig,gen,ov)):board.paste(Image.fromarray(pix).resize((N,N)),(x0+5,85+j*(N+17)))
 board.save(out/'actual-positive-comparison.jpg',quality=93)
 # One compact genuine rear comparison at actual source and generated labels, plus prediction.
 i=6;b=5;y,x=divmod(b,3);imgs=[];orig=np.asarray(Image.fromarray(origRGB[y*512:(y+1)*512,x*512:(x+1)*512]).resize((320,320))).copy();gen=np.asarray(Image.fromarray(aiRGB[y*512:(y+1)*512,x*512:(x+1)*512]).resize((320,320))).copy();ov=gen.copy()
 for k,col in [(3,np.array([44,160,44])),(4,np.array([188,189,34]))]:orig[native[b]==k]=col
 for k,col in [(3,[0,235,255]),(4,[237,28,150])]:
  m=predicted[i,k][0];ov[m&~binary_erosion(m)]=col
 bb=Image.new('RGB',(984,386),'#edf2f7');d=ImageDraw.Draw(bb);d.text((10,8),'Actual original rear view | two confirmed opposite semantic color-ID swaps',font=font(19),fill='#152a40')
 for j,(im,t)in enumerate(zip((orig,gen,ov),('Known native owner truth','Existing AI output','Frozen visibility proxy contours'))):
  d.text((j*328+5,36),t,font=font(14),fill='#152a40');bb.paste(Image.fromarray(im),(j*328+4,61))
 bb.save(out/'actual-rear-swap.jpg',quality=94)
 result={'scope':'Retrospective actual Q3/e12 semantic color-ID conflicts on known original CC0 source, not physical chirality/geometry; existing Q5/e1 original Fischl result unchanged','actualCandidateFreezeSHA':sha(c/'freeze.json'),'sourceQualificationSHA':sha(D/'qualification.json'),'truthLedgerSHA':sha(q/'truth-ledger.json'),'actualRows':rows,'nativeCoherentControls':ns,'nativeLocalization':loc,'generatedHeldKnownPositive':ps,'generatedFrontDescriptiveAnchor':aps,'gates':gates,'passed':sum(gates.values()),'totalGates':len(gates),'overall':all(gates.values()),'actualBoardSHA':sha(out/'actual-positive-comparison.jpg'),'actualRearBoardSHA':sha(out/'actual-rear-swap.jpg'),'elapsedS':time.monotonic()-st,'processMaxRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 write(out/'result.json',result)
 print('native',ns,'localization',loc,'AI',ps,'anchor',aps,'gates',gates,'actual elapsed',result['elapsedS'],'peak',result['processMaxRSSKiB'],flush=True)
 print('actual primary positives',[(r['view'],r['cue'],r['actualOppositeSideSwap'],r['decisions'])for r in pos],flush=True)
if __name__=='__main__':main()
