"""Independent actual direct GLR replay and source / old ROI / corrected ROI / fit board."""
import argparse,json,hashlib
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from ai_edge_litert.interpreter import Interpreter
from gnm.shape import gnm_numpy,gnm_landmarks
ap=argparse.ArgumentParser()
for k in ('original','old','corrected','coordinate-audit','out'):ap.add_argument('--'+k,type=Path,required=True)
a=ap.parse_args();orig,old,p,o=a.original,a.old,a.corrected,a.out
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ha=lambda x:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
v1=json.load(open(old/'receipt.json'));r=json.load(open(p/'receipt.json'));c=r['cases'][0];prev=next(x for x in v1['cases'] if x['role']=='pilot')
assert c['role']=='pilot' and c['status']=='fitted' and c['verifiedGLRExpandedROI']=={'size':[448,448],'origin':[0,0]}
src=Image.open(p/'pilot-input.png').convert('RGB');ar=np.asarray(src)
assert np.array_equal(ar,np.asarray(Image.open(old/'pilot-input.png').convert('RGB')))
assert ha(ar)==c['cropRGBSHA256']==prev['cropRGBSHA256']
t=p/'pilot-dense-targets.npz';g=p/'pilot-fit-geometry.npz';assert h(t)==c['denseTargetsSaved']['sha256'] and h(g)==c['geometrySaved']['sha256']
with np.load(t) as z:
 points=z['points'].reshape(729,2);mask=z['mask'].reshape(729);assert mask.all() and np.isfinite(points).all()
with np.load(g) as z:
 arrays={k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype),'finite':bool(np.isfinite(z[k]).all())} for k in z.files}
 assert all(x['finite'] for x in arrays.values()) and z['vertices'].shape==(17821,3) and z['triangles'].shape==(35324,3)
cfg=json.load(open(orig/'config.json'));pr=next(x for x in cfg['roster'] if x['role']=='pilot' and x['frame']==240);manual=np.array(list(pr['points'].values()))
fit=np.asarray(c['final']['sparseProjected']);assert abs(np.mean(np.linalg.norm(manual-fit,axis=1))-c['final']['manualSparseMeanPx'])<1e-8
oldmark=manual.min(0);b=manual.max(0);w,hp=b-oldmark
box=np.array([oldmark[0]-.13*w,oldmark[1]-.45*hp,b[0]+.13*w,b[1]+.05*hp],np.float32)
center=box[:2]+(box[2:]-box[:2])/2;side=np.float32(max(box[2:]-box[:2]));sq=np.array([side,side],np.float32)
top=(center-sq/2).astype(np.float32);center=top+sq/2;sq=(sq*np.float32(1.2)).astype(np.float32);top=(center-sq/2).astype(np.float32)
scale=np.array([448.,448.],np.float32)/sq;M=np.hstack([np.diag(scale),(-top*scale)[:,None]]).astype(np.float32)
crop=cv2.warpAffine(ar,M,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
audit=json.load(open(a.coordinate_audit));ac=next(x for x in audit['cases'] if x['role']=='pilot')
assert ha(crop)==ac['modes']['officialROI']['cropRgbSha256']
meta=json.load(open(orig/'weights/glr_metadata.json'))['signatures'][0]['tasks'][0]['landmarks']
assert h(orig/'weights/glr_head_small.tflite')==cfg['glr_sha256'] and h(orig/'weights/gnm_head.npz')==cfg['model_sha256']
i=Interpreter(model_path=str(orig/'weights/glr_head_small.tflite'),num_threads=2);i.allocate_tensors();q=i.get_signature_runner('serving_default')(image=ar[None])[meta['coordinates_key']][0]
delta=q-points;assert q.shape==(729,2)
model=gnm_numpy.GNM.from_custom_file(orig/'weights/gnm_head.npz');v,s=model.vertices_and_landmarks(gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
fs=np.array([s[inds].mean(0) for inds in cfg['points'].values()])
ids=np.array(meta['landmark_indices'],int);near=np.linalg.norm(fs[:,None]-v[ids][None],axis=-1).argmin(1)
# Old input image and rectangle are reconstructed exactly from source box metadata.
source=src.copy();draw=ImageDraw.Draw(source);draw.rectangle(tuple(np.r_[top,top+sq]),outline='#ee6860',width=3);draw.rectangle((2,2,445,445),outline='#24a557',width=3)
dense=src.copy();draw=ImageDraw.Draw(dense)
for x,y in points[mask]:draw.ellipse((x-1.35,y-1.35,x+1.35,y+1.35),fill='#36bb55')
for (x,y),(u,vv) in zip(manual,fit):draw.line((x,y,u,vv),fill='#ff595e',width=2);draw.ellipse((x-3,y-3,x+3,y+3),fill='#00e7fb')
ims=[source,Image.fromarray(crop),dense,Image.open(p/'pilot-fit.png').convert('RGB')]
board=Image.new('RGB',(1830,625),(247,248,250));dr=ImageDraw.Draw(board);f='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def txt(pos,s,sz=18,heavy=False,col='#293843'):dr.text(pos,s,font=ImageFont.truetype(bold if heavy else f,sz),fill=col)
txt((18,10),'Pilot | same actual input, different internal GLR crop',26,True)
txt((18,46),'Red rectangle: original internal ROI · green rectangle: corrected full-image ROI · 729 green points: actual corrected detector targets',17)
labels=['448×448 source / ROI boundaries','Previous internal 448×448 GLR input','Corrected full image + real targets','Actual stock fitted mesh overlay']
for j,(im,label) in enumerate(zip(ims,labels)):
 x=12+j*455;txt((x,78),label,17,True);board.paste(im,(x,106))
txt((18,562),f'Original ROI {sq[0]:.1f}px square, then resized to 448. Corrected ROI 448px square. Manual final error {prev["final"]["manualSparseMeanPx"]:.2f} → {c["final"]["manualSparseMeanPx"]:.2f}px.',18)
txt((18,588),'The corrected fit is aligned much better, but realistic eye, nose, mouth and ear forms remain unsuitable for this anime reference.',18,col='#924b32')
out=o/'Pilot-GNM-full-head-actual-comparison.jpg';board.save(out,quality=92,subsampling=0)
rr={'scope':'One actual Pilot source intervention, same official model/predictors/fitter and stock rendering repair; common bbox changed. Exact actual previous internal ROI RGB reconstructed and actual corrected dense targets independently replayed. No original mesh or raw point arrays in public artifact.','originalV1CPUReceiptSHA256':h(old/'receipt.json'),'v3ReceiptSHA256':h(p/'receipt.json'),'actualGeometrySHA256':h(g),'actualDenseTargetsSHA256':h(t),'actualGeometryChecks':arrays,'actualValidDenseTargetCount':int(mask.sum()),'independentDirectDenseMeanDifferencePx':float(np.linalg.norm(delta,axis=1).mean()),'independentDirectDenseMaxComponentDifferencePx':float(abs(delta).max()),'independentDirectMappedSparseManualMeanPx':float(np.linalg.norm(q[near]-manual,axis=1).mean()),'actualV3DenseMappedSparseManualMeanPx':float(np.linalg.norm(points[near]-manual,axis=1).mean()),'originalROI':{'size':sq.tolist(),'origin':top.tolist(),'inputRGBSHA256':ha(crop)},'correctedROI':c['verifiedGLRExpandedROI'],'originalImagesSHA256':{'source':h(p/'pilot-input.png'),'originalROIProjection':h(old/'pilot-landmarks.png'),'correctedProjection':h(p/'pilot-landmarks.png'),'correctedStockMesh':h(p/'pilot-fit.png')},'comparisonSHA256':h(out),'manualFinalErrorReductionFraction':1-c['final']['manualSparseMeanPx']/prev['final']['manualSparseMeanPx']}
(o/'pilot-full-head-verification.json').write_text(json.dumps(rr,indent=2)+'\n')
print(rr['originalROI'],rr['correctedROI'],rr['comparisonSHA256'],rr['independentDirectDenseMeanDifferencePx'])
