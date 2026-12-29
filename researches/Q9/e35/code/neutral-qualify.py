"""Neutral only actual PC/Mobile rest plus existing diagnostic clips; no target shape access."""
from pathlib import Path
import hashlib,json,time,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(__import__('os').environ['ANIMAKE_E35_REPO']);sys.path[:0]=[str(R/'base/qa'),str(R/'researches/Q9/e6')]
from posed_glb import PosedGLB
from render_views import Camera,raster,clay,visible_edges
from geometry import closest_many
D=Path(__import__('os').environ['ANIMAKE_E35_SOURCE_DIR']);N=('PC','Mobile');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();M=[PosedGLB(D/f'{n}-original-copy.glb')for n in N];A=[np.load(D/f'{n}-source-private.npz')for n in N];first=[];rows=[]
for n,m,a in zip(N,M,A):
 p=m.doc['meshes'][0]['primitives'][0];sid=np.asarray(m.array(p['attributes']['_SOURCE_VERTEX_ID']),int).ravel();u,ii=np.unique(sid,return_index=True);assert np.array_equal(u,np.arange(len(a['P'])));first.append(ii);r={ 'name':n,'sourceNPZSHA':sha(D/f'{n}-source-private.npz'),'sourceGLBSHA':sha(D/f'{n}-original-copy.glb'),'PCount':len(a['P']),'triangleCount':len(a['F']),'nativeNames':a['morph_names'].tolist(),'nativeBones':len(a['joints']),'nativeClipNames':[q['name']for q in m.doc['animations']],'nativeBindSHA':hashlib.sha256(a['bind'].tobytes()).hexdigest()};rows.append(r)
P,F=A[0]['P'],A[0]['F'];Q,H=A[1]['P'],A[1]['F'];roi=np.flatnonzero(Q[:,0]>.39);i,b,h,d=closest_many(P,F,Q[roi]);W=A[0]['W'];Z=A[1]['W'];pW=np.einsum('ni,nij->nj',b,W[F[i]]);dm=pW.argmax(1)!=Z[roi].argmax(1);pose=[]
for clip,tm in [('Finger_L_curl',.33),('Finger_L_curl',.66),('Combined_L',.5)]:
 p,q=[m.parts(clip=clip,time=tm)[0].points[ii]for m,ii in zip(M,first)];srcDisp=np.einsum('ni,nij->nj',b,(p-P)[F[i]]);tarDisp=(q-Q)[roi];de=np.linalg.norm(srcDisp-tarDisp,axis=1)*1000;pose.append({'clip':clip,'time':tm,'neutralAssociationActualMotionRMSMM':float(np.sqrt(np.mean(de*de))),'P95MM':float(np.percentile(de,95)),'maxMM':float(de.max()),'over2mm':int(np.sum(de>2))})
controls={}
for n in ['Hand_M','LowerArm_M','LowerArm_Slim']:
 k=A[0]['morph_names'].tolist().index(n);assert n in A[1]['morph_names'];mag=np.linalg.norm(A[0]['morphP'][k],axis=1);j=np.flatnonzero(mag>1e-7);controls[n]={'actualPCControlActiveRows':len(j),'actualPCMaxMM':float(mag.max()*1000),'actualPCLeftHandActiveRows':int(np.sum(P[j,0]>.39)),'MobileActualAuthorControlMetadataName':n}
rec={'sources':rows,'neutralLeftHandMobileRows':len(roi),'closestPCNeutralRestMedianMM':float(np.median(d)*1000),'closestPCNeutralRestP95MM':float(np.percentile(d,95)*1000),'closestPCNeutralRestMaxMM':float(d.max()*1000),'dominantBoneMismatchCount':int(dm.sum()),'neutralRigMotionDiagnostics':pose,'sourcePCActualControls':controls,'targetMorphDataAccessed':False,'scope':'Actual same creator CC0 separately authored density variants; diagnostic native exported rig motions, not original source capture. No B association computed, no target motion control accessed.'};Path('neutral-qualification.json').write_text(json.dumps(rec,indent=2)+'\n')
# actual registration illustrations, front of source hand uses top/view of palm
centre=(Q[roi].min(0)+Q[roi].max(0))/2;span=float(max(np.ptp(Q[roi],0)) *1.12);im=Image.new('RGB',(1100,650),'#e7edf0');dr=ImageDraw.Draw(im);f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',20);g=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',16);dr.text((12,6),'Actual Siroino PC / independently authored Mobile | neutral native rest and wire',font=f,fill='#253d53')
for row,(n,p,faces)in enumerate([(N[0],P,F),(N[1],Q,H)]):
 sel=p[faces,0].min(1)>.37;face=faces[sel]
 for col,(yaw,pitch,wire)in enumerate([(0,0,False),(0,90,False),(0,90,True)]):
  c=Camera(centre,span,yaw,pitch,(280,350));xyz=c(p);hit,ba,dep=raster(xyz,face,c.size,one_sided=False);img=clay(p,face,hit,c)
  if wire:img[visible_edges(xyz,face,dep,c.span*.0009)]=[44,64,86]
  x=10+col*363;y=45+row*295;im.paste(Image.fromarray(img),(x,y));dr.text((x+5,y+255),n+' | '+['front','top','top wire'][col],font=g,fill='#46566a')
im.save('actual-neutral-comparison.jpg',quality=90);print(sha(Path('neutral-qualification.json')),sha(Path('actual-neutral-comparison.jpg')))
