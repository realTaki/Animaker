"""Source prep and independent truth qualification. No proxy fit or decision scoring."""
from pathlib import Path
import json,sys,hashlib,os,time,resource,math
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;S=D/'source-staging';E1=S/'original-e1';E11=S/'original-e11';E12=S/'original-e12';PR=S/'private-native-labels'
sys.path.insert(0,str(E1))
from source_capture import C,camera,sha,write
from two_sided_raster import raster
# Original e12 parser is imported source-free; environment only needed for its unused original qualification main.
os.environ['ANIMAKE_E11_REPLAY']=str(E11);os.environ['ANIMAKE_E10_REPLAY']=str(E11);sys.path.insert(0,str(E12))
import qualify as q12
cfg=json.loads((E11/'camera.json').read_text());native=np.load(PR/'truth_triangles.npy',allow_pickle=False)
N=320;assert int(C['raster'])==N
TARGET=np.array(cfg['target_m']);SCALE=cfg['evaluation_scale_px_per_m']*N/512
SIZES=[v['triangles']for v in cfg['isolation']];IDS=np.repeat(np.arange(1,8,dtype=np.uint8),SIZES);assert native.shape==(2345,3,3) and SIZES[2:4]==[48,48]
TRAIN=[(0,0,'train-truth-1')]+[(cfg['held11'][i-1][0],cfg['held11'][i-1][1],f'held11-{i}')for i in (1,2,3,4,7,8)]
TEST=[(i+1,y,0)for i,y in enumerate(cfg['fit_yaws'])]
assert [list(v[:2])for v in TRAIN]==[[0,0],[22.5,0],[-22.5,0],[67.5,0],[-67.5,0],[157.5,0],[-157.5,0]]
def readlab(n):
 a=np.load(PR/f'{n}-visible-label.npy',allow_pickle=False);assert a.shape==(512,512) and set(np.unique(a))<=set(range(8));return a
def resize(a):return np.asarray(Image.fromarray(a).resize((N,N),Image.Resampling.NEAREST))
def ctr(m):
 y,x=np.where(m);return np.array([x.mean()+.5,y.mean()+.5])if len(x)else None
def compact_context():
 outP=[];outF=[];off=0;parts=[]
 for k in (1,2,5,6,7):
  raw=native[IDS==k].reshape(-1,3);p,iv=np.unique(raw,axis=0,return_inverse=True);f=iv.reshape(-1,3)
  idx=np.floor(p/C['context_voxel_m']+.5).astype(int);_,inv=np.unique(idx,axis=0,return_inverse=True)
  num=np.bincount(inv);Q=np.zeros((len(num),3));np.add.at(Q,inv,p);Q/=num[:,None]
  F=inv[f];F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
  norm=np.linalg.norm(np.cross(Q[F[:,1]]-Q[F[:,0]],Q[F[:,2]]-Q[F[:,0]]),axis=1);F=F[norm>1e-14]
  _,ix=np.unique(np.sort(F,axis=1),axis=0,return_index=True);F=F[np.sort(ix)]
  outP.append(Q);outF.append(F+off);off+=len(Q);parts.append({'source_id':k,'sourceT':int((IDS==k).sum()),'coarseV':len(Q),'coarseT':len(F)})
 return np.concatenate(outP),np.concatenate(outF),parts
def main():
 import subprocess;subprocess.run(['sha256sum','-c','qualification-lock.sha256'],cwd=D,check=True);st=time.monotonic()
 # Exact source known geometry/label relationship: verify all 12 distinct archived original native truth masks independently via frozen native double sided raster, no fit.
 P=native.reshape(-1,3);F=np.arange(len(P)).reshape(-1,3);checks={}
 for y,e,n in TRAIN+[(y,e,f'train-truth-{i}')for i,y,e in TEST[1:]]:
  c=camera(y,e,TARGET,cfg['evaluation_scale_px_per_m']);R=np.array(c['R']);x=(P-TARGET)@R.T;project=np.c_[256+x[:,0]*c['scale'],256-x[:,1]*c['scale'],x[:,2]];h,_,d=raster(project,F,(512,512),one_sided=False);lab=np.zeros((512,512),np.uint8);v=h>=0;lab[v]=IDS[h[v]];old=readlab(n)
  delta=int(np.count_nonzero(lab!=old));assert delta<=4,(n,delta);checks[n]={'actualRasterLabelPixelDifference':delta,'archivedLabelSHA':sha(PR/f'{n}-visible-label.npy')}
 # Source-free color parser of preexisting generated sheet, known fixed palette mapping from prompt, no Hungarian.
 fg,ai,rawsize=q12.parse(E12/'ai-color-sheet.png');assert tuple(rawsize)==(1536,1024)
 nativeLab=np.stack([readlab(f'train-truth-{i}')for i,y,e in TEST]);srcFore=nativeLab>0
 prior=json.loads((E12/'qualification.json').read_text());oldviews=prior['views'];iq=[];border=np.zeros((512,512),bool);border[:2]=border[-2:]=True;border[:,:2]=border[:,-2:]=True
 for i in range(6):
  m=srcFore[i];a=fg[i];l=ai[i];v={'view':i+1,'iou':float((m&a).sum()/(m|a).sum()),'area':float(a.mean()),'border':float(a[border].mean()),'paletteFraction':float((l>0).sum()/max(1,a.sum())),'nativeForegroundLabeled':float(((l>0)&m).sum()/m.sum())}
  v['qualifies']=bool(v['iou']>=.85 and .03<=v['area']<=.75 and v['border']<=.02 and v['paletteFraction']>=.90 and v['nativeForegroundLabeled']>=.90)
  assert abs(v['iou']-oldviews[i]['native_ai_iou'])<1e-12;iq.append(v)
 # Fold selection and truth categories fixed before proxy fitting; eval-only arrays.
 ep=D/'eval-only';ep.mkdir(exist_ok=False);rows=[]
 for i,y,e in TEST:
  for k in (3,4):
   m=nativeLab[i-1]==k;n=int(m.sum());cnt=np.bincount(ai[i-1][m],minlength=8);winner=int(np.argmax(cnt[1:])+1)if n else 0;share=float(cnt[winner]/n)if n else None;expected=float(cnt[k]/n)if n else None
   if not iq[i-1]['qualifies'] or n<100:truth='unknown'
   elif winner!=k and expected<=.2 and share>=.6:truth='positive'
   elif winner==k and expected>=.65:truth='negative'
   else:truth='unknown'
   rows.append({'view':i,'yaw':y,'elevation':e,'cue':k,'sourceTrueVisiblePixels512':n,'actualAIExpectedRecall512':expected,'actualAIDominantPaletteID':winner,'actualAIDominantShare512':share,'actualCountsOnNativeCue512':cnt.tolist(),'truth':truth,'oppositeSideSwap':bool(truth=='positive'and winner==7-k),'diagnosticAnchorAngle':i==1})
 pos=[r for r in rows if r['truth']=='positive'and not r['diagnosticAnchorAngle']];opp=[r for r in pos if r['oppositeSideSwap']]
 np.savez_compressed(ep/'frozen-source-observation-labels.npz',native512=nativeLab,generated512=ai,native320=np.stack([resize(a)for a in nativeLab]),generated320=np.stack([resize(a)for a in ai]))
 write(ep/'truth-ledger.json',{'scope':'Existing actual source label truth with fixed color palette from original prompt, not Hungarian and not physical relocation','rows':rows,'primaryPositiveCount':len(pos),'primaryOppositeSwapCount':len(opp),'sourceSheetSHA':sha(E12/'ai-color-sheet.png'),'actualOracleNativeArraySHA':sha(PR/'truth_triangles.npy'),'actualNativeRastersReplay':checks,'actualGeneratedSourceQuality':iq,'sourceObservationLabelPacketSHA':sha(ep/'frozen-source-observation-labels.npz')})
 # Native fit qualification and isolated input packet. No generated or true held label in prepared.
 prep=D/'prepared';prep.mkdir(exist_ok=False);labs=np.stack([resize(readlab(n))for _,_,n in TRAIN]);cams=[camera(y,e,TARGET,SCALE)for y,e,n in TRAIN]
 cq={}
 for k in (3,4):
  m=labs==k;v=[int(a.sum())for a in m];side=ctr(m[0]);ax=np.array([z['R'][:2]for a,z in zip(m,cams)if a.sum()>=8]).reshape(-1,3);rank=int(np.linalg.matrix_rank(ax));good=v[0]>=8 and side is not None and abs(side[0]-160)>=2 and sum(n>=8 for n in v)>=3 and rank==3
  cq[str(k)]={'visibleNativeTrainPixels320':v,'sourceFrontCentroid320':side.tolist()if side is not None else None,'actualCameraSpanRank':rank,'qualifies':bool(good)}
 P0,F0,parts=compact_context();np.savez_compressed(prep/'coarse-noncue-context.npz',P=P0,I=F0);np.savez_compressed(prep/'native-fit-masks.npz',labels320=labs)
 qualified=all(v['qualifies']for v in cq.values()) and len(pos)>=2 and len(opp)>=1 and all(v['qualifies']for v in iq)
 ptr={'sourceInputManifestSHA':sha(S/'manifest.sha256'),'qualificationLockSHA':sha(D/'qualification-lock.sha256'),'nativeSourceFitCameras':cams,'sourceNativeContextParts':parts,'sourceNativeNoncueT':int(sum(p['sourceT']for p in parts)),'coarseContextT':int(len(F0)),'coarseContextV':int(len(P0)),'actualCVSourceQualification':cq,'fitMaskSHA':sha(prep/'native-fit-masks.npz'),'coarseContextSHA':sha(prep/'coarse-noncue-context.npz'),'fitContainsNoGeneratedObservationOrCueGeometry':True,'sourceQualificationPass':qualified}
 write(prep/'receipt.json',ptr)
 write(D/'qualification.json',{'sourceQualified':qualified,'sourceActualNativeCamerasReplayed':checks,'nativeTraining':cq,'primaryGeneratedPositiveCount':len(pos),'primaryOppositeSwapCount':len(opp),'primaryGeneratedNegativeCount':sum(r['truth']=='negative'and not r['diagnosticAnchorAngle']for r in rows),'primaryGeneratedUnknownCount':sum(r['truth']=='unknown'and not r['diagnosticAnchorAngle']for r in rows),'anchorGeneratedDescriptiveCount':sum(r['diagnosticAnchorAngle']for r in rows),'sourceTrueConflictLabelsSealedPreFit':sha(ep/'truth-ledger.json'),'preparedReceiptSHA':sha(prep/'receipt.json'),'actualGeneratedSourceQualityPass':all(v['qualifies']for v in iq),'elapsedS':time.monotonic()-st,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
 print('source qualification',qualified,'native',cq,'positive',[(r['view'],r['cue'],r['actualAIDominantPaletteID'],r['actualAIDominantShare512'])for r in pos],'opposite',len(opp),'source controls/unknown',[(r['view'],r['cue'],r['truth'])for r in rows],flush=True)
if __name__=='__main__':main()
