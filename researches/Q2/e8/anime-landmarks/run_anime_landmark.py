"""One fixed anime-specific HRNetV2 landmark-only baseline in Q2/e8.
Official pinned public MIT checkpoint/code. No detector downloads, no fitting,
no tuning after result, no role changes. Known/manual bbox is input, not measured
automatic face detection. Same actual original 448 crops/manual labels.
"""
import argparse,hashlib,json,time,sys,platform,resource
from pathlib import Path
import numpy as np,cv2,torch
from PIL import Image,ImageDraw,ImageFont
from safetensors import safe_open
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--original',type=Path,required=True);ap.add_argument('--coordinate-audit',type=Path,required=True);ap.add_argument('--model-dir',type=Path,default=P);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();R=a.original;D=a.out
assert not(D/'receipt.json').exists()
def sh(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
cfg=json.loads((R/'config.json').read_text());prev=json.loads(a.coordinate_audit.read_text());m=a.model_dir;acq=json.loads((m/'acquisition.json').read_text());protocol=json.loads((P/'protocol.json').read_text())
assert sh(R/'config.json')==protocol['originalConfigSha256']=='fa4452242ce4c8262cb9b58c0bb202db9dec52886794810902bef788c7b109d5'
assert sh(a.coordinate_audit)==protocol['priorCoordinateAuditSha256']=='1aa0fad78c45ed9e3e6d4dc72ad7d67e947f60a8af7f34b7f2bed703c9788e21'
assert acq['sourceRevision']==protocol['sourceRevision'];assert acq['modelRevision']==protocol['modelRevision']
assert sh(m/'model.safetensors')==acq['modelSha256']
assert all(sh(m/'upstream'/x['path'])==x['sha256'] for x in acq['sourceFiles'])
assert sh(m/'upstream/assets/landmarks.jpg')==protocol['officialDiagramSha256']
assert sh(Path(__file__))==protocol['scriptSha256']
# Import pinned official landmark module without package-level automatic
# detector/torchvision imports. The namespace package has no __init__.py;
# weight reader, all HRNet layers/preprocessing/flip/DARK decode are exact.
sys.path.insert(0,str(m/'upstream'))
from anime_face_detector._landmark import load_landmark_model,bbox_xyxy2xywh,bbox_xywh2cs,get_affine_transform,IMAGE_SIZE,BBOX_PADDING,FLIP_PAIRS
torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
t=time.perf_counter();model=load_landmark_model(str(m/'model.safetensors'),device='cpu');cold=time.perf_counter()-t
with safe_open(str(m/'model.safetensors'),framework='pt',device='cpu')as f:meta=f.metadata()
assert IMAGE_SIZE==(256,256)and BBOX_PADDING==1.25
names=list(cfg['points']);sel=np.array([protocol['manualSemanticIndexMap'][n]for n in names],int)
assert sel.tolist()==[11,13,12,15,17,19,18,21,23,24,26,2]
def coord_overlay(im,manual,pred=None,colour='#ff284c',all28=None):
 z=im.copy();d=ImageDraw.Draw(z)
 if all28 is not None:
  for i,(x,y,s)in enumerate(all28):
   if x>=0 and y>=0:
    d.ellipse((x-1.4,y-1.4,x+1.4,y+1.4),fill='#a400e4')
 for i,(x,y)in enumerate(manual):
  d.ellipse((x-2.4,y-2.4,x+2.4,y+2.4),fill='#00e2e8')
  if pred is not None:
   u,v=pred[i];d.line((x,y,u,v),fill=colour,width=1);d.ellipse((u-2.0,v-2.0,u+2.0,v+2.0),fill=colour)
 return z
rows=[];panels=[];runs=3
for role,frame in protocol['roster']:
 r=next(x for x in cfg['roster']if x['role']==role and x['frame']==frame)
 q=next(x for x in prev['cases']if x['role']==role and x['frame']==frame)
 im=Image.open(R/'inputs'/r['input']).convert('RGB');rgb=np.asarray(im)
 assert im.size==(448,448)and sh(R/'inputs'/r['input'])==r['sha256']and dsha(rgb)==q['sourceRgbSha256']
 pts=np.array([r['points'][n]for n in names],float);lo=pts.min(0);hi=pts.max(0);w,h=hi-lo
 box=np.array([lo[0]-.13*w,lo[1]-.45*h,hi[0]+.13*w,hi[1]+.05*h],np.float32)
 assert np.array_equal(box,np.asarray(q['officialRegisteredBoxXYXY'],np.float32))
 # Same fixed provided ROI prior, native anime model's own 1.25 padding.
 # Public official detector.detect receives BGR image and internally RGB.
 bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
 x0=time.perf_counter();z=model.detect(bgr,box,flip_test=True,return_heatmap=False)[0];first=time.perf_counter()-x0
 assert z.shape==(28,3)and np.isfinite(z).all()
 times=[]
 for k in range(runs):
  tt=time.perf_counter();zz=model.detect(bgr,box,flip_test=True,return_heatmap=False)[0];times.append(time.perf_counter()-tt);assert np.array_equal(zz,z)
 pred=z[sel,:2];score=z[sel,2];err=np.linalg.norm(pred-pts,axis=1)
 usable=(score>0)&np.all(pred>=0,axis=1)&np.all(pred<=448,axis=1)
 ref=q['modes']['head']['manualMappedNearestMeanPx'];off=q['modes']['officialROI']['manualMappedNearestMeanPx']
 row={'role':role,'frame':frame,'sourceRgbSha256':dsha(rgb),'givenBboxXYXY':box.tolist(),'manualLabelCount':len(names),'finitePositiveScoreInBounds':int(usable.sum()),'manualAll12MAEPx':float(err.mean()),'manualAll12MaxPx':float(err.max()),'within5Count':int((err<=5).sum()),'within10Count':int((err<=10).sum()),'perLabelErrorPx':dict(zip(names,map(float,err))),'rawHeatmapScoreMean':float(score.mean()),'rawHeatmapScoreMin':float(score.min()),'scoresAtLeast02Count':int((score>=.2).sum()),'scoresAtLeast04Count':int((score>=.4).sum()),'priorDirectGLRFullHeadMAEPx':ref,'priorDirectGLROfficialROIMAE':off,'relativeImprovementVsPriorGLRFullHead':float((ref-err.mean())/ref),'firstImageSeconds':first,'warmMedianSeconds':float(np.median(times)),'warmMinSeconds':float(np.min(times)),'warmMaxSeconds':float(np.max(times)),'repeatExact':True}
 row['candidateHeuristicGate']=bool(usable.all()and err.mean()<=15 and err.max()<=30 and (err<=10).sum()>=9 and row['relativeImprovementVsPriorGLRFullHead']>=.2)
 # actual official crop reconstructed for reader without changing inference.
 center,scale=bbox_xywh2cs(bbox_xyxy2xywh(box[None])[0],aspect_ratio=1,padding=BBOX_PADDING)
 trans=get_affine_transform(center,scale,0,IMAGE_SIZE);crop=cv2.warpAffine(rgb,trans,IMAGE_SIZE,flags=cv2.INTER_LINEAR);row['nativeHRNetCropRGBSha256']=dsha(crop)
 rows.append(row);panels.append((role,im,pts,pred,z,Image.fromarray(crop),q));print(role,'MAE',row['manualAll12MAEPx'],'max',row['manualAll12MaxPx'],'PCK10',row['within10Count'],'score',row['rawHeatmapScoreMean'],'warm',row['warmMedianSeconds'],'gate',row['candidateHeuristicGate'],flush=True)
W=230;H=264;board=Image.new('RGB',(5*W,48+H*4),'white');d=ImageDraw.Draw(board)
f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12);b=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',14)
for j,x in enumerate(['Actual manual source','Previous GLR full head','Previous GLR official ROI','HRNet native crop (256)','HRNet 28 pts / 12 scored']):d.text((j*W+5,8),x,font=b,fill='black')
d.text((5,28),'Cyan = manual • red = corresponding predicted landmarks • purple = all 28 HRNet landmarks',font=f,fill='black')
for i,(role,im,pts,pred,z,cr,q)in enumerate(panels):
 imgs=[coord_overlay(im,pts),coord_overlay(im,pts,np.asarray(q['modes']['head']['nearestProjected'])),coord_overlay(im,pts,np.asarray(q['modes']['officialROI']['nearestProjected'])),cr,coord_overlay(im,pts,pred,all28=z)]
 for j,im in enumerate(imgs):board.paste(im.resize((W,W)),(j*W,48+i*H))
 r=rows[i];d.text((5,48+i*H+W+4),f"{role.capitalize()}: GLR head {r['priorDirectGLRFullHeadMAEPx']:.2f} px; GLR official ROI {r['priorDirectGLROfficialROIMAE']:.2f}; HRNet {r['manualAll12MAEPx']:.2f} px, within10 {r['within10Count']}/12",font=b,fill='black')
board.save(D/'actual-anime-landmark-comparison.jpg',quality=91)
res={'scope':'Exactly one official anime-specific HRNetV2 inference-only baseline. Four same actual historical 448 crops, source/manual bbox known, explicit 28-to-12 semantic correspondence from official diagram before inference. No model detection metric, no automatic 3D, no independent calibration/holdout. Human control is out-of-domain, not part of anime gate. Raw heatmap peaks not calibrated uncertainty.','protocolSha256':sh(P/'protocol.json'),'sourceRevision':acq['sourceRevision'],'modelRevision':acq['modelRevision'],'modelSha256':acq['modelSha256'],'modelBytes':acq['modelBytes'],'modelMetadata':meta,'coldModelLoadSec':cold,'parameterCount':sum(p.numel()for p in model.parameters()),'actualTorchVersion':torch.__version__,'actualCv2Version':cv2.__version__,'actualNumpyVersion':np.__version__,'logicalCPU':__import__('os').cpu_count(),'threads':2,'peakRSSMiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'manualSemanticIndexMap':protocol['manualSemanticIndexMap'],'cases':rows,'allThreeAnimeHeuristicGate':all(r['candidateHeuristicGate']for r in rows if r['role']!='human'),'boardSha256':sh(D/'actual-anime-landmark-comparison.jpg')}
(D/'receipt.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print('result',sh(D/'receipt.json'),'board',res['boardSha256'])
