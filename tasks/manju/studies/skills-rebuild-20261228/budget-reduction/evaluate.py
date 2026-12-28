"""Same-view actual GLB geometry, texture, source masks and native pose preservation.
No shape changes, no new fit, original frozen reference and camera use."""
import sys, json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
D,O,R=map(Path,sys.argv[1:4]);original=D/'manju-rebuild.glb';reduced=O/'manju-semantic-reduced.glb'
# Use exact prior raster + color adapter, add only true camera-depth output to return.
code=(D/'render-board.py').read_text().split('# Full actual 5 source frames',1)[0].replace('mask=fg)','mask=fg,depth=depth)')
saved=sys.argv;sys.argv=['renderer',str(R),str(D)];exec(compile(code,'existing renderer definitions + depth return','exec'),globals());sys.argv=saved
begin=time.monotonic()
A=load(original);B=load(reduced);metadata=json.load(open(D/'visual-metrics.json'));record=[]
def calc(a,b):
 assert a['mask'].any() and b['mask'].any()
 common=a['mask']&b['mask'];d=np.abs(a['depth'][common]-b['depth'][common])*1000
 return {'maskIoU':float(common.sum()/(a['mask']|b['mask']).sum()),'symmetricEdgePx':metric(a['mask'],b['mask'])['symmetricEdgePx'],'commonPixels':int(common.sum()),'depthMAEMm':float(d.mean()),'depthP95Mm':float(np.percentile(d,95))}
def add(rows,labels,pics,names):
 for k,(p,n) in enumerate(zip(pics,names)):rows[k].append(p);labels[k].append(n)
def saveboard(rows,labels,filename):
 # Reuse original board writer but direct it to optimization folder.
 global D;old=D;D=O;board(rows,labels,filename,len(rows[0]));D=old
# Same full camera roster and raw source masks. Reuse source crop pixels from actual
# immutable original visual board, not a source regeneration.
srcboard=Image.open(D/'full-body-source-actual.jpg');rows=[[],[],[],[],[]];labels=[[] for _ in rows]
for i,p in enumerate(metadata['full']):
 f=p['registration']['frame'];yaw=p['yawNominal'];a=render(A,yaw,[0,(1.6798+.01092)/2,0],(1.6798-.01092)*540/484,(540,320));b=render(B,yaw,[0,(1.6798+.01092)/2,0],(1.6798-.01092)*540/484,(540,320))
 sm=np.array(Image.open(D/'registered-mask-evidence'/f'full-f{f}-source.png'))>0;om=np.array(Image.open(D/'registered-mask-evidence'/f'full-f{f}-final.png'))>0
 assert np.array_equal(om,a['mask'])
 st=calc(a,b);st.update(sourceBefore=metric(sm,a['mask']),sourceAfter=metric(sm,b['mask']),f=f,yaw=yaw,domain='full');record.append(st)
 s=np.asarray(srcboard.crop((i*320,0,(i+1)*320,540)));add(rows,labels,[s,a['color'],b['color'],a['clay'],b['clay']],[f'Source f{f}',f'43,002T {yaw}',f'25,088T {yaw}',f'Before clay {yaw}',f'After clay {yaw}'])
saveboard(rows,labels,'full-before-after.jpg')
headonly=lambda p:p.split('/')[0] in ('head','eye.R','eye.L','mouth')
AH=load(original,filter=headonly);BH=load(reduced,filter=headonly);srcboard=Image.open(D/'bare-head-source-actual.jpg');rows=[[],[],[],[],[]];labels=[[] for _ in rows]
for i,p in enumerate(metadata['bare']):
 f=p['registration']['frame'];yaw=p['yawNominal'];a=render(AH,yaw,[0,5.36*.273,0],350/285*.273,(350,320));b=render(BH,yaw,[0,5.36*.273,0],350/285*.273,(350,320))
 sm=np.array(Image.open(D/'registered-mask-evidence'/f'bare-f{f}-source.png'))>0;om=np.array(Image.open(D/'registered-mask-evidence'/f'bare-f{f}-final.png'))>0
 remap=int((om!=a['mask']).sum());st=calc(a,b);st.update(sourceBefore=metric(sm,a['mask'],slice(20,305)),sourceAfter=metric(sm,b['mask'],slice(20,305)),legacyNormalizedMaskDiffPixels=remap,f=f,yaw=yaw,domain='bare');record.append(st)
 s=np.asarray(srcboard.crop((i*320,0,(i+1)*320,350)));add(rows,labels,[s,a['color'],b['color'],a['clay'],b['clay']],[f'Source f{f}',f'Before {yaw}',f'After {yaw}',f'Before clay {yaw}',f'After clay {yaw}'])
saveboard(rows,labels,'bare-before-after.jpg')
# Visible source-feature region exact old/new head/hair camera, no change to camera scale.
bm=json.load(open(D/'matched-bust-receipt.json'));rows=[[],[],[],[]];labels=[[] for _ in rows]
for yaw in bm['yawDegrees']:
 a=render(A,yaw,bm['targetM'],bm['spanM'],tuple(bm['dimensionsHW']));b=render(B,yaw,bm['targetM'],bm['spanM'],tuple(bm['dimensionsHW']))
 st=calc(a,b);st.update(domain='bust',yaw=yaw);record.append(st)
 add(rows,labels,[a['color'],b['color'],a['clay'],b['clay']],[f'Before color {yaw}',f'After color {yaw}',f'Before clay {yaw}',f'After clay {yaw}'])
saveboard(rows,labels,'bust-before-after.jpg')
# Native exact selected vertex correspondence is tested at all existing animation states.
m0=PosedGLB(original);m1=PosedGLB(reduced);sel=json.load(open(O/'selection-map.json'));pose=[];rows=[[],[]];labels=[[] for _ in rows]
for anim in m0.doc['animations']:
 n=anim['name']
 for t in (0.,.25,.5,.75,1.):
  a0={p.name:p for p in m0.parts(clip=n,time=t)};b0={p.name:p for p in m1.parts(clip=n,time=t)}
  maxerr=max(float(np.max(np.abs(a0[k].points[v]-b0[k].points))) for k,v in sel.items());assert maxerr<=1e-12
  aa=load(original,clip=n,time=t);bb=load(reduced,clip=n,time=t)
  a=render(aa,25,[0,.84,0],1.84,(520,310));b=render(bb,25,[0,.84,0],1.84,(520,310))
  st=calc(a,b);st.update(clip=n,time=t,selectedWorldDeltaMaxM=maxerr);pose.append(st)
  if t==.5:add(rows,labels,[a['color'],b['color']],[n+' before',n+' reduced'])
saveboard(rows,labels,'pose-before-after.jpg')
def stats(v):
 return {'meanIoU':float(np.mean([x['maskIoU'] for x in v])),'worstIoU':float(np.min([x['maskIoU'] for x in v])),'meanDepthMAEMm':float(np.mean([x['depthMAEMm'] for x in v])),'worstDepthP95Mm':float(np.max([x['depthP95Mm'] for x in v])),'meanDepthP95Mm':float(np.mean([x['depthP95Mm'] for x in v]))}
summary={'static':stats(record),'pose':stats(pose),'domains':{}}
for domain in ('full','bare','bust'):
 v=[x for x in record if x['domain']==domain];s=stats(v)
 if domain!='bust':
  s['meanSourceIoUBefore']=float(np.mean([x['sourceBefore']['iou'] for x in v]));s['meanSourceIoUAfter']=float(np.mean([x['sourceAfter']['iou'] for x in v]));s['worstSourceIoUChange']=float(np.min([x['sourceAfter']['iou']-x['sourceBefore']['iou'] for x in v]));s['sourceMeanEdgeBefore']=float(np.mean([x['sourceBefore']['symmetricEdgePx'] for x in v]));s['sourceMeanEdgeAfter']=float(np.mean([x['sourceAfter']['symmetricEdgePx'] for x in v]))
 summary['domains'][domain]=s
gate={'staticMask':summary['static']['meanIoU']>=.97 and summary['static']['worstIoU']>=.94,'depth':summary['static']['meanDepthMAEMm']<=1.3 and summary['static']['meanDepthP95Mm']<=4,'source':all(summary['domains'][k]['meanSourceIoUAfter']-summary['domains'][k]['meanSourceIoUBefore']>=-.01 and summary['domains'][k]['worstSourceIoUChange']>=-.02 for k in ('full','bare')),'poseMask':summary['pose']['meanIoU']>=.95 and summary['pose']['worstIoU']>=.92}
out={'originalSHA256':hashlib.sha256(original.read_bytes()).hexdigest(),'candidateSHA256':hashlib.sha256(reduced.read_bytes()).hexdigest(),'staticRows':record,'poseRows':pose,'summary':summary,'gates':{k:bool(v) for k,v in gate.items()},'seconds':time.monotonic()-begin,'scope':'same prior historical cameras, exact registered source masks (bare full-GLB coordinate normalization may change boundary by roundoff, recorded), common visible true camera depth in meters converted mm; no blind claim; actual CPU indexed raster and source material; peak and intermediate pose actual readback.'}
(O/'evaluation.json').write_text(json.dumps(out,indent=2));print(summary,gate,flush=True)
