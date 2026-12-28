"""Prospective HRNet reliability in the six existing source views unused by
the first HRNet test. Same exact landmark code/model and 28→12 mapping.
Original visible-only manual annotations, no hidden or new correspondences.
Fixed bbox perturbations for stability measurement, never output selection.
"""
import argparse,hashlib,json,time,sys,resource
from pathlib import Path
import numpy as np,cv2,torch
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--original',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--model-dir',type=Path,default=P);a=ap.parse_args();R=a.original;D=a.out;m=a.model_dir
assert not(D/'receipt.json').exists()
def sh(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rgbsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
cfg=json.loads((R/'config.json').read_text());prior=json.loads((R/'out/result.json').read_text());priorHR=json.loads((m/'out/receipt.json').read_text());oldProtocol=json.loads((m/'protocol.json').read_text());acq=json.loads((m/'acquisition.json').read_text());p=json.loads((P/'oblique-protocol.json').read_text())
assert sh(R/'config.json')==p['originalConfigSha256'];assert sh(R/'out/result.json')==p['priorDirectGLRResultSha256'];assert sh(m/'out/receipt.json')==p['priorHRNetResultSha256'];assert sh(m/'protocol.json')==p['priorHRNetProtocolSha256'];assert sh(Path(__file__))==p['scriptSha256']
assert oldProtocol['manualSemanticIndexMap']==p['manualSemanticIndexMap'];assert acq['sourceRevision']==p['sourceRevision']and acq['modelRevision']==p['modelRevision'];assert sh(m/'model.safetensors')==acq['modelSha256']==p['modelSha256'];assert all(sh(m/'upstream'/x['path'])==x['sha256']for x in acq['sourceFiles'])
assert priorHR['allThreeAnimeHeuristicGate']
sys.path.insert(0,str(m/'upstream'))
from anime_face_detector._landmark import load_landmark_model,IMAGE_SIZE,BBOX_PADDING
assert IMAGE_SIZE==(256,256)and BBOX_PADDING==1.25
torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
t0=time.perf_counter();model=load_landmark_model(str(m/'model.safetensors'),device='cpu');loadSec=time.perf_counter()-t0
Rows=[];panels=[]
for r0 in p['roster']:
 r=next(r for r in cfg['roster']if r['role']==r0['role']and r['frame']==r0['frame'])
 assert r['input']==r0['input']and r['sha256']==r0['sourcePngSha256']and r['yaw_nominal']==r0['sourceNominalYawDeg']and r['near']==r0['priorNearRegistrationLabel']
 labels=list(r['points']);assert labels==r0['originalObservedLabels']and labels==list(r['points'])
 idx=np.array([p['manualSemanticIndexMap'][n]for n in labels],int)
 img=Image.open(R/'inputs'/r['input']).convert('RGB');ar=np.asarray(img);assert img.size==(448,448)and sh(R/'inputs'/r['input'])==r0['sourcePngSha256'] and rgbsha(ar)==r0['sourceRgbSha256']
 pts=np.array([r['points'][n]for n in labels],float);lo=pts.min(0);hi=pts.max(0);w,h=hi-lo
 box=np.array([lo[0]-.13*w,lo[1]-.45*h,hi[0]+.13*w,hi[1]+.05*h],np.float32)
 center=(box[:2]+box[2:])/2;size=box[2:]-box[:2]
 B=[box]+[(np.r_[center-size*factor/2,center+size*factor/2]).astype(np.float32)for factor in (.9,1.1)]
 bgr=cv2.cvtColor(ar,cv2.COLOR_RGB2BGR);allz=[];times=[]
 for bb in B:
  t=time.perf_counter();z=model.detect(bgr,bb,flip_test=True,return_heatmap=False)[0];times.append(time.perf_counter()-t)
  assert z.shape==(28,3)and np.isfinite(z).all();allz.append(z[idx])
 Z=np.stack(allz);base=Z[0,:,:2];scores=Z[:,:,2];allPts=Z[:,:,:2]
 err=np.linalg.norm(base-pts,axis=1)
 spread=np.max(np.linalg.norm(allPts[:,None]-allPts[None,:],axis=-1),axis=(0,1));mins=scores.min(0)
 inbounds=np.all((allPts>=0)&(allPts<=448),axis=(0,2));validAll=inbounds&(np.all(scores>0,axis=0))
 baseValid=(scores[0]>0)&np.all((base>=0)&(base<=448),axis=1)
 angleGate=abs(r['yaw_nominal'])<=45
 accepted=validAll&(mins>=.8)&(spread<=6)&angleGate
 # Prior direct GLR full-head measurement used exactly these already
 # observed labels; no new prior fit or image inference.
 glr=next(v for v in prior['glrRows']if v['role']==r['role']and v['frame']==r['frame']and v['crop']=='head')
 assert glr['manualMappedCount']==len(labels)
 mae=float(err.mean());ref=glr['manualPointMaePx'];gain=(ref-mae)/ref
 gate=bool(baseValid.all()and mae<=15 and err.max()<=30 and int((err<=10).sum())>=np.ceil(.75*len(err))and gain>=.2)
 note={'role':r['role'],'frame':r['frame'],'priorOriginalSplit':r['split'],'nominalYawDeg':r['yaw_nominal'],'actualSourceRgbSha256':rgbsha(ar),'manualObservedLabels':labels,'observedCount':len(labels),'unobservedCount':12-len(labels),'basePositiveInBoundsCount':int(baseValid.sum()),'baseManualMAEPx':mae,'baseManualMaxPx':float(err.max()),'baseWithin5Count':int((err<=5).sum()),'baseWithin10Count':int((err<=10).sum()),'baseRawPeakMean':float(scores[0].mean()),'baseRawPeakMin':float(scores[0].min()),'baseHigherThan08Count':int((scores[0]>=.8).sum()),'priorGLRFullHeadManualMAEPx':ref,'relativeGainVsPriorGLR':float(gain),'baseHeuristicAccuracyGate':gate,'anglesSupportedByTentativeGate':bool(angleGate),'roiPerturbationFactors':[1,.9,1.1],'roiPairwiseMaxMedianPx':float(np.median(spread)),'roiPairwiseWorstPx':float(spread.max()),'scoreMinAcrossAllCrops':float(mins.min()),'tentativeAcceptedCount':int(accepted.sum()),'tentativeCorrectWithin10':int((accepted&(err<=10)).sum()),'tentativeFalseAcceptBeyond10':int((accepted&(err>10)).sum()),'tentativeCoverageFraction':float(accepted.mean()),'actualWithin10PrecisionAccepted':float((accepted&(err<=10)).sum()/accepted.sum())if accepted.any()else None,'baseInferenceSeconds':times[0],'perturbationInferenceSeconds':times[1:],'perLabel':[{'label':n,'semanticIndex':int(i),'baseErrorPx':float(e),'baseRawPeak':float(s),'minimumRawPeak3':float(mn),'maxPairwiseCropDriftPx':float(d),'allCropsInBounds':bool(v),'tentativeAccepted':bool(k)} for n,i,e,s,mn,d,v,k in zip(labels,idx,err,scores[0],mins,spread,validAll,accepted)]}
 # Optional existing near label is a prior registration designation,
 # not new observed visibility. All supplied labels are scored primarily.
 if r['near'] in ('L','R') and len(labels)==12:
  ss=np.array([n[0] in ('L','R')and n[0]==r['near'] and n[1:]in('outer','inner','upper','lower')for n in labels]);fs=np.array([n[0] in('L','R')and n[0]!=r['near']and n[1:]in('outer','inner','upper','lower')for n in labels])
  note['priorNearEyeOnlyMAEPx']=float(err[ss].mean());note['priorFarButOriginallyObservedEyeMAEPx']=float(err[fs].mean())
 Rows.append(note);panels.append((img,pts,Z,accepted,note));print(r['role'],r['frame'],r['yaw_nominal'],'MAE',mae,'max',err.max(),'within10',note['baseWithin10Count'],'GLR',ref,'stable',note['roiPairwiseMaxMedianPx'],note['roiPairwiseWorstPx'],'accepted/correct',note['tentativeAcceptedCount'],note['tentativeCorrectWithin10'],'gate',gate,flush=True)
# Compact actual six-view overlay; no source or predicted points for
# unobserved eye shown. Each row two view groups for the role.
W=216;H=270;hdr=52;board=Image.new('RGB',(6*W,hdr+3*H),'white');draw=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',13)
for group in range(2):
 for j,t in enumerate(('Actual source / visible marks','HRNet base source residual','Fixed crops / tentative gate')):
  draw.text(((group*3+j)*W+5,6),t,fill='black',font=bold)
draw.text((5,27),'Cyan manual; red base residual; blue/purple fixed ROI scale predictions; green accepted candidate; grey/red abstain. No hidden points scored.',fill='black',font=font)
def panel(img,pts,Z,accepted,kind):
 z=img.copy();d=ImageDraw.Draw(z);base=Z[0,:,:2]
 for i,(x,y)in enumerate(pts):
  d.ellipse((x-2.5,y-2.5,x+2.5,y+2.5),fill='#00dbe9')
  if kind==1:
   u,v=base[i];d.line((x,y,u,v),fill='#e70038',width=1);d.ellipse((u-2,v-2,u+2,v+2),fill='#e70038')
  if kind==2:
   u,v=base[i]
   for k,c in [(1,'#2462ff'),(2,'#c127f4')]:
    q,r=Z[k,i,:2];d.line((u,v,q,r),fill=c,width=2);d.ellipse((q-1.5,r-1.5,q+1.5,r+1.5),fill=c)
   c='#1dc750'if accepted[i]else'#d63635';d.ellipse((u-3,v-3,u+3,v+3),outline=c,width=2)
 return z.resize((W,W))
for i,(im,pts,Z,accept,r)in enumerate(panels):
 y=hdr+(i//2)*H;x=(i%2)*3*W
 for j in range(3):board.paste(panel(im,pts,Z,accept,j),(x+j*W,y))
 s=f"{r['role'].capitalize()} {r['nominalYawDeg']:+.0f}°  |  {r['observedCount']} observed   HRNet {r['baseManualMAEPx']:.2f}px / prior GLR {r['priorGLRFullHeadManualMAEPx']:.2f}px"
 v=f"Within10 {r['baseWithin10Count']}/{r['observedCount']}  |  stable+score+angle accepted {r['tentativeAcceptedCount']}, correct {r['tentativeCorrectWithin10']}; max drift {r['roiPairwiseWorstPx']:.1f}px"
 draw.text((x+5,y+W+4),s,fill='black',font=bold);draw.text((x+5,y+W+23),v,fill='black',font=font)
board.save(D/'actual-oblique-reliability.jpg',quality=92)
def aggregate(rows):
 n=sum(x['observedCount']for x in rows);ok=sum(x['tentativeAcceptedCount']for x in rows);correct=sum(x['tentativeCorrectWithin10']for x in rows)
 return {'views':len(rows),'observations':n,'baseWeightedMAEPx':sum(x['baseManualMAEPx']*x['observedCount']for x in rows)/n,'baseWithin10Count':sum(x['baseWithin10Count']for x in rows),'baseAccuracyGatesPassed':sum(x['baseHeuristicAccuracyGate']for x in rows),'tentativeAccepted':ok,'tentativeCorrect':correct,'tentativeFalseAccept':ok-correct,'tentativeCoverage':ok/n,'tentativePrecisionWithin10':correct/ok if ok else None}
out={'scope':'Prospective six historical source crops unused in first HRNet test; not genuinely new unseen source data. Original registered manual-visible feature set only. Same model, weight, native preprocessing and fixed map. Base is only accuracy output, .9/1.1 crop changes for stability only. Raw scores not calibrated, nominal yaw estimated. Tentative acceptance a predeclared agent-review heuristic, not proof of 3D visibility or correctness. No new detector/model fit.','protocolSha256':sh(P/'oblique-protocol.json'),'modelSha256':p['modelSha256'],'priorHRNetFrontResultSha256':p['priorHRNetResultSha256'],'sourceOriginalGLRReceiptSha256':p['priorDirectGLRResultSha256'],'runtime':{'torch':torch.__version__,'numpy':np.__version__,'cv2':cv2.__version__,'threads':2,'modelLoadSeconds':loadSec,'peakRSSMiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},'views':Rows,'all':aggregate(Rows),'nominalOblique45OrLess':aggregate([x for x in Rows if abs(x['nominalYawDeg'])<=45]),'nominalBeyond45':aggregate([x for x in Rows if abs(x['nominalYawDeg'])>45]),'boardSha256':sh(D/'actual-oblique-reliability.jpg')}
(D/'receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('receipt',sh(D/'receipt.json'),'board',out['boardSha256'],flush=True)
