"""Freeze the exact six original fit-view HRNet predictions; reproduce earlier
recorded scalar errors before any GNM fit. No held view/model call."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,cv2,torch
from PIL import Image
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--original',type=Path,required=True);ap.add_argument('--hrnet',type=Path,required=True);a=ap.parse_args();R=a.original;M=a.hrnet
def sh(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rgbsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
p=json.loads((P/'protocol.json').read_text());cfg=json.loads((R/'config.json').read_text());acq=json.loads((M/'acquisition.json').read_text());front=json.loads((M/'out/receipt.json').read_text());oblique=json.loads((M/'oblique-out/receipt.json').read_text());oldp=json.loads((M/'protocol.json').read_text())
assert sh(Path(__file__))==p['extractScriptSha256'];assert sh(R/'config.json')==p['originalConfigSha256'];assert sh(M/'out/receipt.json')==p['priorHRNetFrontalReceiptSha256'];assert sh(M/'oblique-out/receipt.json')==p['priorHRNetObliqueReceiptSha256'];assert oldp['manualSemanticIndexMap']==p['manualSemanticIndexMap']
assert acq['modelSha256']==sh(M/'model.safetensors')==p['hrnetModelSha256'];assert all(sh(M/'upstream'/x['path'])==x['sha256']for x in acq['sourceFiles'])
sys.path.insert(0,str(M/'upstream'))
from anime_face_detector._landmark import load_landmark_model
torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
model=load_landmark_model(str(M/'model.safetensors'),device='cpu')
names=list(cfg['points']);idx=[p['manualSemanticIndexMap'][n]for n in names]
rows=[]
for z in p['trainingRoster']:
 r=next(r for r in cfg['roster']if r['role']==z['role']and r['frame']==z['frame']and r['split']=='fit')
 assert r['sha256']==z['sourcePngSha256']and list(r['points'])==names
 img=Image.open(R/'inputs'/r['input']).convert('RGB');rgb=np.asarray(img);assert img.size==(448,448)and sh(R/'inputs'/r['input'])==r['sha256']and rgbsha(rgb)==z['sourceRgbSha256']
 q=np.array([r['points'][n]for n in names],float);lo=q.min(0);hi=q.max(0);w,h=hi-lo
 box=np.array([lo[0]-.13*w,lo[1]-.45*h,hi[0]+.13*w,hi[1]+.05*h],np.float32)
 t=time.perf_counter();v=model.detect(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),box,flip_test=True,return_heatmap=False)[0][idx];sec=time.perf_counter()-t
 err=np.linalg.norm(v[:,:2]-q,axis=1);assert np.isfinite(v).all()and np.all(v[:,2]>0)and np.all((v[:,:2]>=0)&(v[:,:2]<=448))
 if r['yaw_nominal']==0:
  prev=next(x for x in front['cases']if x['role']==r['role']and x['frame']==r['frame']);ep=np.array([prev['perLabelErrorPx'][n]for n in names]);priorReceipt=p['priorHRNetFrontalReceiptSha256']
 else:
  prev=next(x for x in oblique['views']if x['role']==r['role']and x['frame']==r['frame']);ep=np.array([x['baseErrorPx']for x in prev['perLabel']]);priorReceipt=p['priorHRNetObliqueReceiptSha256']
 assert abs(err-ep).max()<1e-5,(r['role'],r['frame'],abs(err-ep).max())
 rows.append({'role':r['role'],'frame':r['frame'],'input':r['input'],'originalVideoCropXYXY':r['crop'],'inputWidthHeight':[448,448],'sourceRgbSha256':rgbsha(rgb),'sourcePngSha256':r['sha256'],'bboxUserProvidedXYXY':box.tolist(),'semanticPoints':{n:v[j,:2].tolist()for j,n in enumerate(names)},'rawPeakByLabel':dict(zip(names,map(float,v[:,2]))),'directManualMAEPx':float(err.mean()),'priorPerLabelErrorMaxDifferencePx':float(abs(err-ep).max()),'previousReceiptSha256':priorReceipt,'seconds':sec})
 print(r['role'],r['frame'],'exact previous error',float(err.mean()),float(abs(err-ep).max()),flush=True)
private={'scope':'Private role predictions in original 448 registered crop pixel x/y; no held images or observations inferred here. Same prior model and fixed manual bbox. Do not publish predicted coordinate arrays; source/config/aggregate and ordinary render board suffice.','protocolSha256':sh(P/'protocol.json'),'hrnetModelSha256':p['hrnetModelSha256'],'rows':rows}
(P/'hrnet-train-private.json').write_text(json.dumps(private,indent=2,allow_nan=False)+'\n')
print('predictionFreeze',sh(P/'hrnet-train-private.json'),flush=True)
