"""Q2/e4 real known-camera study, existing Fischl actual component.
No game source data or geometry output to repository. Uses true source only
for controlled image/mask/marker acquisition and held evaluation; candidate
has independent observed-ray footprint and a fixed polynomial depth basis.
"""
from __future__ import annotations
import argparse,hashlib,json,math,collections
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt,label
from scipy.spatial import ConvexHull,Delaunay
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def world(a):
 b=np.asarray(a,float)[...,[0,2,1]].copy();b[...,2]*=-1;return b
def camera(target,scale,W,yaw,elev):
 a,e=np.radians([yaw,elev]);near=np.array([np.cos(e)*np.sin(a),np.sin(e),np.cos(e)*np.cos(a)])
 right=np.array([np.cos(a),0.,-np.sin(a)]);up=np.cross(near,right)
 r=np.stack([right,up,near]);A=np.stack([scale*right,-scale*up]);off=np.array([W/2,W/2])-A@target
 return {'yaw':yaw,'elev':elev,'target':target,'scale':scale,'W':W,'R':r,'A':A,'off':off}
def project(P,c):
 q=(P-c['target'])@c['R'].T;z=q[:,2];xy=P@c['A'].T+c['off'];return np.c_[xy,z]
def raster(P,F,c,N=None):
 W=c['W'];Q=project(P,c);dep=np.full((W,W),-np.inf);tid=np.full((W,W),-1,np.int32)
 rgb=np.full((W,W,3),[42,44,48],float) if N is not None else None
 light=np.array([-.36,.75,.78]);light/=np.linalg.norm(light)
 for i,idx in enumerate(F):
  a,b,d=Q[idx];den=(b[1]-d[1])*(a[0]-d[0])+(d[0]-b[0])*(a[1]-d[1])
  if abs(den)<1e-10:continue
  x0=max(0,math.floor(min(a[0],b[0],d[0])));x1=min(W-1,math.ceil(max(a[0],b[0],d[0])))
  y0=max(0,math.floor(min(a[1],b[1],d[1])));y1=min(W-1,math.ceil(max(a[1],b[1],d[1])))
  if x1<x0 or y1<y0:continue
  xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
  u=((b[1]-d[1])*(xx-d[0])+(d[0]-b[0])*(yy-d[1]))/den
  v=((d[1]-a[1])*(xx-d[0])+(a[0]-d[0])*(yy-d[1]))/den;w=1-u-v
  z=u*a[2]+v*b[2]+w*d[2];r=dep[y0:y1+1,x0:x1+1]
  hit=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(z>r)
  if not hit.any():continue
  r[hit]=z[hit];tid[y0:y1+1,x0:x1+1][hit]=i
  if rgb is not None:
   n=u[...,None]*N[i,0]+v[...,None]*N[i,1]+w[...,None]*N[i,2]
   n/=np.maximum(np.linalg.norm(n,axis=-1)[...,None],1e-12)
   # Diagnostic matte only, actual source authored normals and fixed world
   # light. Two-sided geometry acquisition, normals oriented toward view.
   n*=np.where((n@c['R'][2])<0,-1.,1.)[...,None]
   k=.45+.55*np.clip(n@light,0,1);rgb[y0:y1+1,x0:x1+1][hit]=k[hit,None]*np.array([228,218,200])
 mask=tid>=0;assert np.array_equal(mask,np.isfinite(dep))
 return {'mask':mask,'depth':dep,'tid':tid,'rgb':None if rgb is None else np.uint8(rgb.clip(0,255))}
def hull_iou(mask):
 y,x=np.where(mask);p=np.c_[x+.5,y+.5]
 if len(p)<4:return None
 try:
  h=ConvexHull(p);poly=Delaunay(p[h.vertices]);xx,yy=np.meshgrid(np.arange(x.min(),x.max()+1)+.5,np.arange(y.min(),y.max()+1)+.5)
  hm=poly.find_simplex(np.c_[xx.ravel(),yy.ravel()],tol=1e-10)>=0
  return float(mask.sum()/hm.sum())
 except Exception:return None
def iou(a,b):
 u=np.count_nonzero(a|b);return 1. if not u else float(np.count_nonzero(a&b)/u)
def supports(mask,dirs):
 yy,xx=np.where(mask);assert len(xx)>0
 p=np.c_[xx+.5,yy+.5];return (p@dirs.T).max(axis=0)+.5*np.abs(dirs).sum(axis=1)
def foot(front,c):
 m=front['mask'];assert label(m,np.ones((3,3),int))[1]==1
 yy,xx=np.where(m);assert len(xx)>40
 center=np.array([np.mean(xx+.5),np.mean(yy+.5)])
 rad=.5*max(xx.max()-xx.min()+1,yy.max()-yy.min()+1)/c['scale']
 assert rad>0
 theta=np.arange(64)*2*np.pi/64;bound=[];gaps=[]
 for t in theta:
  v=np.array([np.cos(t),np.sin(t)]);rs=np.arange(0,2.4*rad*c['scale'],.25)
  q=center+rs[:,None]*v;px=np.floor(q[:,0]).astype(int);py=np.floor(q[:,1]).astype(int)
  ok=(px>=0)&(px<c['W'])&(py>=0)&(py<c['W'])
  h=np.zeros(len(rs),bool);h[ok]=m[py[ok],px[ok]]
  j=np.flatnonzero(h);assert len(j)
  g=np.flatnonzero(~h[:j[-1]+1]);gaps.append(len(g)*.25)
  bound.append(center+(rs[j[-1]]+.125)*v)
 assert max(gaps)<=2.,('frontal radial footprint non-star shaped',max(gaps))
 # Candidate ring vertices in camera-independent fixed physical XY;
 # depth samples only produced by candidate polynomial.
 ring=np.array(bound);pix=[center];F=[]
 for k in range(1,6):pix.extend(center+(ring-center)*k/5)
 for j in range(64):F.append([0,1+(j+1)%64,1+j])
 for k in range(1,5):
  for j in range(64):
   a=1+(k-1)*64+j;b=1+(k-1)*64+(j+1)%64;d=1+k*64+j;g=1+k*64+(j+1)%64
   F.extend([[a,g,d],[a,b,g]])
 pix=np.array(pix);# front screen y down, world Y up
 XY=np.c_[c['target'][0]+(pix[:,0]-c['W']/2)/c['scale'],c['target'][1]-(pix[:,1]-c['W']/2)/c['scale']]
 cent=np.array([c['target'][0]+(center[0]-c['W']/2)/c['scale'],c['target'][1]-(center[1]-c['W']/2)/c['scale']])
 F=np.asarray(F,int);P=np.c_[XY,np.full(len(XY),c['target'][2])]
 normal=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])[:,2]
 if np.any(normal<0):F[normal<0]=F[normal<0][:,[0,2,1]]
 assert np.all(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])[:,2]>1e-12)
 candidateMask=raster(P,F,c)['mask'];err=iou(m,candidateMask)
 assert err>=.93,('frontal source footprint unsupported',err)
 return {'XY':XY,'F':F,'center':cent,'scale':rad,'zref':c['target'][2],'actualFrontFootprintIoU':err,'maxRayGapPx':float(max(gaps))}
def basis(uv):
 u,v=uv.T;return np.c_[np.ones(len(u)),u,v,u*u,u*v,v*v,u**3,u*u*v,u*v*v,v**3]
def model(foot,a):
 return np.c_[foot['XY'],foot['zref']+foot['scale']*(basis((foot['XY']-foot['center'])/foot['scale'])@a)]
def actual_markers(front,c):
 valid=binary_erosion(front['mask'],iterations=2);yy,xx=np.where(valid);p=np.c_[xx+.5,yy+.5];assert len(p)>=9
 lo=p.min(0);hi=p.max(0);ids=[]
 for y in [.25,.5,.75]:
  for x in [.25,.5,.75]:
   target=lo+(hi-lo)*[x,y];order=np.argsort(np.linalg.norm(p-target,axis=1),kind='stable')
   q=next((int(i)for i in order if all(np.linalg.norm(p[i]-p[j])>=6 for j in ids)),None)
   if q is not None:ids.append(q)
 xy=p[ids];world=np.c_[c['target'][0]+(xy[:,0]-c['W']/2)/c['scale'],c['target'][1]-(xy[:,1]-c['W']/2)/c['scale'],front['depth'][yy[ids],xx[ids]]+c['target'][2]]
 # Exact controlled visible source points via existing source depth raster,
 # not source coordinates given to fitter. Only projected observations used.
 return world
def visible_marker_obs(markers,actual,c):
 q=project(markers,c);out=[]
 for i,(x,y,z)in enumerate(q):
  a,b=int(math.floor(x)),int(math.floor(y));visible=False
  for k in range(max(0,b-1),min(c['W'],b+2)):
   for j in range(max(0,a-1),min(c['W'],a+2)):
    if actual['mask'][k,j] and abs(actual['depth'][k,j]-z)<1.5/c['scale']:visible=True
  if visible:out.append({'id':i,'frontXY':markers[i,:2].copy(),'observed2D':np.array([x,y])})
 return out
def fit_arm(foot,views,markers,useMarkers,regularizer):
 # Train function receives only exact calibrated cameras, observed source
 # mask supports and optional 2D marker observations, no source triangle,
 # depth, source mesh object, or held view.
 xy=foot['XY'];B=basis((xy-foot['center'])/foot['scale']);P=np.c_[xy,np.full(len(xy),foot['zref'])]
 K=len(views[0]['dirs']);V=[]
 seen=collections.defaultdict(set)
 for ix,(v,obs) in enumerate(zip(views,markers)):
  c=v['camera'];dirs=v['dirs'];proj=P@c['A'].T+c['off'];base=proj@dirs.T
  dz=(c['A'][:,2]@dirs.T)*foot['scale'];mobs=[]
  if useMarkers:
   for o in obs:
    bb=basis(((o['frontXY']-foot['center'])/foot['scale'])[None,:])[0]
    p=np.r_[o['frontXY'],foot['zref']];oo=p@c['A'].T+c['off']-o['observed2D']
    jav=c['A'][:,2,None]*foot['scale']*bb[None,:];mobs.append((oo,jav))
    if c['yaw'] or c['elev']:seen[o['id']].add(ix)
  V.append((base,dz,v['support'],mobs))
 if useMarkers and sum(len(q)>=2 for q in seen.values())<3:return {'status':'abstain','reason':'insufficient triangulatable visible marker identities','markerCoverage':{str(k):len(v)for k,v in seen.items()}}
 def raw(a,jac=False,reg=True):
  rr=[];JJ=[]
  z=B@a
  for base,dz,sup,mobs in V:
   m=base+z[:,None]*dz[None,:];idx=np.argmax(m,axis=0);rr.extend((m[idx,np.arange(K)]-sup)/np.sqrt(K))
   JJ.extend(B[idx]*dz[:,None]/np.sqrt(K))
   if mobs:
    w=1/np.sqrt(2*len(mobs))
    for b,J in mobs:rr.extend((b+J@a)*w);JJ.extend(J*w)
  if reg:rr.extend(regularizer*a);JJ.extend(np.diag(regularizer))
  return np.array(JJ)if jac else np.array(rr)
 candidates=[]
 for init in [-2.,0.,2.]:
  a=np.zeros(10);a[0]=init
  z=least_squares(lambda a:raw(a),a,jac=lambda a:raw(a,True),bounds=(-6,6),method='trf',max_nfev=160,xtol=1e-10,ftol=1e-10,gtol=1e-9)
  candidates.append(z)
 res=min(candidates,key=lambda z:z.cost)
 sv=np.linalg.svd(raw(res.x,True,False),compute_uv=False);rank=int((sv>sv[0]*1e-8).sum())if len(sv)and sv[0]>0 else 0
 return {'status':'frozen candidate','coef':res.x.tolist(),'nfev':int(res.nfev),'optimizerSuccess':bool(res.success),'startCosts':[float(x.cost)for x in candidates],'observationOnlyRMSE':float(np.sqrt(np.mean(raw(res.x,False,False)**2))),'observationSingularValues':sv.tolist(),'rank':rank,'condition':float(sv[0]/sv[-1])if rank==10 else None,'markerCoverage':{str(k):len(v)for k,v in seen.items()}}
def compare(a,b):
 A=a['mask'];B=b['mask'];s=A&~binary_erosion(A);t=B&~binary_erosion(B);dist=None
 if s.any()and t.any():dist=.5*(distance_transform_edt(~s)[t].mean()+distance_transform_edt(~t)[s].mean())
 both=A&B;dif=(a['depth'][both]-b['depth'][both])*1000
 return {'iou':iou(A,B),'sourcePixels':int(A.sum()),'candidatePixels':int(B.sum()),'contourMeanPx':float(dist)if dist is not None else None,'commonVisibleDepthRMSEmm':float(np.sqrt(np.mean(dif*dif)))if len(dif)else None,'sourceVisibleCommonFraction':float(both.sum()/A.sum())if A.any()else None}
def geometry(P,F):
 T=P[F];N=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);a=np.linalg.norm(N,axis=1)/2
 out={'V':len(P),'triangles':len(F),'minTriangleAreaM2':float(min(a)),'degenerate':int((a<1e-12).sum()),'negativeXYDirections':int((N[:,2]<=0).sum())}
 # The fixed star-shaped XY mesh is single-valued and consistently wound;
 # an actual independent cross gate is additionally invoked when available.
 import importlib.util,os
 path=os.getenv('ANIMAKER_STRICT_GATE')
 if path:
  spec=importlib.util.spec_from_file_location('strict_gate',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);out['actualStrictSelfCross']=int(len(m.exact(P,F,np.ones(len(F),bool))))
 return out
def geometric_normals(P,F):
 T=P[F];n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);G=np.zeros_like(P)
 for k in range(3):np.add.at(G,F[:,k],n)
 G/=np.maximum(np.linalg.norm(G,axis=1),1e-15)[:,None];return G[F]
def board(out,source,results,keys,cameras,front):
 # True source and real fitted meshes rendered using same cameras. Show
 # 3 held directions and one front (fit diagnostic), common crop per column.
 klist=[(0,0),keys[0],keys[2],keys[4]]
 rows=['Actual private source']+list(results)
 W,H=210,230;im=Image.new('RGB',(W*len(klist),32+(H+18)*len(rows)),'#1b2430');d=ImageDraw.Draw(im);d.text((8,7),'Q2/e4 | actual source and fixed-camera real fitted surfaces | controlled isolated patch',fill='white')
 for i,k in enumerate(klist):
  src=source[k];m=src['mask'];yy,xx=np.where(m)
  if len(xx):
   x0=max(0,xx.min()-12);x1=min(640,xx.max()+13);y0=max(0,yy.min()-12);y1=min(640,yy.max()+13)
  else:x0,y0,x1,y1=240,240,400,400
  # Enlarge based on actual source crop only, same across all arms.
  for j,name in enumerate(rows):
   a=src if j==0 else results[name].get(k)
   if a is None:continue
   rgb=np.array(a['rgb'],copy=True);A=src['mask'];B=a['mask'];aa=A&~binary_erosion(A);bb=B&~binary_erosion(B)
   if j:rgb[aa]=[255,83,70];rgb[bb]=[34,220,244]
   pix=Image.fromarray(rgb).crop((x0,y0,x1,y1));pix.thumbnail((W-8,H-8),Image.Resampling.LANCZOS)
   x=i*W;y=32+j*(H+18);d.text((x+4,y),name+f' {k[0]:+}/{k[1]:+}',fill='white');im.paste(pix,(x+(W-pix.width)//2,y+18+(H-pix.height)//2))
 im.save(out/'actual-source-held-comparison.jpg',quality=92)
def main(sourceDir,preregPath,out):
 D=Path(sourceDir);out=Path(out);assert not out.exists();out.mkdir(parents=True)
 cfg=json.loads(Path(preregPath).read_text());expected=cfg['source']
 # The actual source metadata parser is kept separate below. Source model
 # is private; only the protocol, summary, and actual diagnostic board are
 # produced in this private output directory.
 P,F,N,target,scale,sourceInfo=load_actual(D,expected)
 W=cfg['camera_acquisition']['resolution'];C=cfg['camera_acquisition']
 trains={'H':[tuple(x)for x in C['horizontal_train']],'Mixed':[tuple(x)for x in C['mixed_train']]}
 held=[tuple(x)for x in C['held']];assert not set(held)&set(sum(trains.values(),[]))
 known=sorted(set(sum(trains.values(),[])));cam={k:camera(target,scale,W,*k)for k in known}
 # Only training and frontal observations acquired before candidate freeze.
 trainImages={k:raster(P,F,cam[k])for k in known};front=trainImages[(0,0)]
 dirs=np.c_[np.cos(np.arange(32)*2*np.pi/32),np.sin(np.arange(32)*2*np.pi/32)]
 prequal={str(k):{'pixels':int(v['mask'].sum()),'sourceHullIoU':hull_iou(v['mask'])}for k,v in trainImages.items()}
 (out/'training-eligibility.json').write_text(json.dumps(prequal,indent=1))
 if any(v['sourceHullIoU']is None or v['sourceHullIoU']<.90 for v in prequal.values()):
  (out/'receipt.json').write_text(json.dumps({'status':'representation rejected before fitting, actual source nonconvex/empty training silhouette','preregSHA':sha(preregPath),'source':sourceInfo,'trainingEligibility':prequal},indent=2));return
 try:fp=foot(front,cam[(0,0)])
 except AssertionError as e:
  (out/'receipt.json').write_text(json.dumps({'status':'representation rejected before fitting','preregSHA':sha(preregPath),'source':sourceInfo,'reason':str(e),'trainingEligibility':prequal},indent=2));return
 sourceMarkers=actual_markers(front,cam[(0,0)]);reg=np.asarray(cfg['fixed_regularizer'])
 # sourceMarkers only used to generate observations; fitter receives no
 # source marker Z or original P/I/N or future held image.
 obs={k:visible_marker_obs(sourceMarkers,trainImages[k],cam[k])for k in known}
 frozen={}
 for name,ks in trains.items():
  v=[{'camera':cam[k],'dirs':dirs,'support':supports(trainImages[k]['mask'],dirs)}for k in ks]
  for use in [False,True]:
   arm=name+('-mask+markers'if use else '-mask');a=fit_arm(fp,v,[obs[k]for k in ks],use,reg)
   if 'coef'in a:a['geometry']=geometry(model(fp,np.asarray(a['coef'])),fp['F'])
   frozen[arm]=a
 # Physical freeze before acquiring any held source masks.
 frozenPath=out/'candidate-freeze.json'
 frozenPath.write_text(json.dumps({'preregSHA':sha(preregPath),'source':sourceInfo,'frontFootprintIoU':fp['actualFrontFootprintIoU'],'maxRayGapPx':fp['maxRayGapPx'],'trainingEligibility':prequal,'actualMarkerIdentities':len(sourceMarkers),'actualVisibleObservationCounts':{str(k):len(x)for k,x in obs.items()},'arms':frozen},indent=2,allow_nan=False))
 # Candidate freeze immutable in this run; actual source truth acquired separately.
 cams={**cam,**{k:camera(target,scale,W,*k)for k in held}}
 sourceImgs={k:raster(P,F,cams[k],N)for k in [(0,0)]+held}
 resultImages={};metrics={}
 for arm,r in frozen.items():
  if 'coef'not in r:metrics[arm]=r;continue
  Q=model(fp,np.asarray(r['coef']));G=geometric_normals(Q,fp['F'])
  train=[compare(trainImages[k],raster(Q,fp['F'],cam[k]))for k in trains[arm.split('-')[0]]]
  imgs={k:raster(Q,fp['F'],cams[k],G)for k in [(0,0)]+held}
  resultImages[arm]=imgs;score={str(k):compare(sourceImgs[k],imgs[k])for k in held}
  src=sourceImgs[(0,0)];pred=imgs[(0,0)];valid=binary_erosion(src['mask'],iterations=2)&pred['mask']
  dis=(src['depth'][valid]-pred['depth'][valid])*1000
  eligible=binary_erosion(src['mask'],iterations=2)
  metrics[arm]={**r,'actualTrainingMeanIoU':float(np.mean([z['iou']for z in train])),'held':score,'heldMeanIoU':float(np.mean([z['iou']for z in score.values()])),'frontTruthVisibleDepthRMSEmm':float(np.sqrt(np.mean(dis**2)))if len(dis)else None,'frontTruthVisibleDepthMAEmm':float(np.mean(abs(dis)))if len(dis)else None,'frontTruthVisibleCoverage':float(valid.sum()/eligible.sum()),'frontTruthVisibleSampleCount':int(valid.sum())}
 board(out,sourceImgs,resultImages,held,cams,front)
 receipt={'status':'real source experiment completed','source':sourceInfo,'preregSHA':sha(preregPath),'frozenCandidatesSHA':sha(frozenPath),'trainingEligibility':prequal,'frontFootprintIoU':fp['actualFrontFootprintIoU'],'arms':metrics,'scope':cfg['scope']}
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))
 # Source-free aggregate includes measured results and hashes, not private
 # fitted coefficients which could reproduce the controlled source shape.
 aggregate={**receipt,'arms':{k:{i:v for i,v in a.items()if i!='coef'}for k,a in metrics.items()}}
 (out/'aggregate.json').write_text(json.dumps(aggregate,indent=2,allow_nan=False))
def load_actual(D,expected):
 # Original private source and component-selection receipt. Final keys
 # follow the already-verified source research adapter on the source host.
 j=D/'private-geometry-arrays.json';c=D/'private-component-receipt.json';f=D/'Avatar_Girl_Bow_Fischl.fbx';cam=D/'camera-observation-receipt.json'
 for p,key in [(j,'geometry_json_sha256'),(c,'component_receipt_sha256'),(f,'fbx_sha256'),(cam,'camera_receipt_sha256')]:assert sha(p)==expected[key],key
 data={o['name']:o for o in json.loads(j.read_text())};inv=json.loads(c.read_text());receipt=json.loads(cam.read_text())
 body=data['Body'];o=next(v for v in inv['objects']if v['name']=='Body');part=o['groups'][0]['components'][15]
 ids=np.asarray(part['triangle_indices'],int);assert len(ids)==50
 F0=np.asarray(body['I'],int)[ids];P0=np.asarray(body['P'],float);used,ii=np.unique(F0,return_inverse=True)
 P=world(P0[used]);F=ii.reshape(-1,3);N=world(np.asarray(body['N'],float)[ids])
 assert np.all(P[:,0]>0)
 target,scale=extract_camera(receipt)
 v=next(v for v in receipt['views']['identity_detail'] if v['yaw_deg']==0 and v['elevation_deg']==0)
 transform=np.array([[1.,0,0],[0,0,1],[0,-1,0]])
 cc=camera(world(target),scale,640,0,0);assert np.allclose(cc['R']@transform,np.array(v['R']),atol=1e-12,rtol=0)
 return P,F,N,world(target),scale,{'sourceGeometrySHA':sha(j),'sourceComponentReceiptSHA':sha(c),'sourceFBXSHA':sha(f),'sourceCameraReceiptSHA':sha(cam),'componentIndex':15,'actualTriangles':len(F),'actualUniqueReferencedVertices':len(P),'sourceAxes':'Blender metres +Z up,-Y forward; transformed X/Y/Z anatomical by fixed orthogonal mapping'}
def extract_camera(receipt):
 # To be bound to actual existing source camera receipt fields after
 # metadata check; no synthetic target or approximate camera fallback.
 v=next(v for v in receipt['views']['identity_detail'] if v['yaw_deg']==0 and v['elevation_deg']==0)
 return np.asarray(v['target'],float),float(v['pixel_scale_px_per_imported_m'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('prereg');p.add_argument('out');a=p.parse_args();main(a.source,a.prereg,a.out)
