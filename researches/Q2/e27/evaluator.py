"""Q2/e27 evaluator, source held geometry opened only after frozen output.
The ROI comparison is a source-specific anterior outline/visible-depth assay,
not complete skull, authored shading or native motion validation."""
from pathlib import Path
import numpy as np, json, struct, hashlib, math, time
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt
from raster_tools import Camera,raster,clay
ROOT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(cond,reason):
 if not cond:raise ValueError(reason)
def pct(v):
 a=np.asarray(v,float)
 if not len(a):return None
 return {'n':len(a),'mean':float(np.mean(a)),'rms':float(np.sqrt(np.mean(a*a))),'p95Abs':float(np.percentile(abs(a),95)),'maxAbs':float(np.max(abs(a)))}
def glb(path,obj):
 b=path.read_bytes();magic,ver,n=struct.unpack_from('<III',b);check(magic==0x46546c67 and ver==2 and n==len(b),'header')
 jl,jtype=struct.unpack_from('<II',b,12);check(jtype==0x4e4f534a,'JSON chunk')
 j=json.loads(b[20:20+jl]);bl,btype=struct.unpack_from('<II',b,20+jl);check(btype==0x004e4942 and 28+jl+bl==len(b),'BIN chunk')
 B=memoryview(b)[28+jl:];check(len(j['buffers'])==1,'binary only')
 def acc(i):
  a=j['accessors'][i];v=j['bufferViews'][a['bufferView']]
  check('sparse' not in a and not a.get('normalized') and not v.get('byteStride') and v.get('buffer',0)==0,'native contiguous accessors')
  dt={5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']];D={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
  off=v.get('byteOffset',0)+a.get('byteOffset',0);size=a['count']*D*np.dtype(dt).itemsize
  check(off+size<=v.get('byteOffset',0)+v['byteLength']<=len(B),'accessor bounds')
  return np.frombuffer(B,dtype=dt,count=a['count']*D,offset=off).reshape(a['count'],D).copy()
 names=[line[2:]for line in obj.read_text().splitlines()if line.startswith('o ')]
 prim=[p for m in j['meshes']for p in m['primitives']];check(len(prim)==len(names),'ordered original OBJ/GLB part identity')
 parts=[];morphs=j['meshes'][0].get('extras',{}).get('targetNames',[])
 for i,p in enumerate(prim):
  V=acc(p['attributes']['POSITION']).astype(float);F=acc(p['indices']).astype(int).reshape(-1,3);N=acc(p['attributes']['NORMAL'])
  check(p.get('mode',4)==4 and np.isfinite(V).all()and np.isfinite(N).all()and len(F) and F.min()>=0 and F.max()<len(V),'native valid finite P/N/I')
  mat=j['materials'][p['material']]['name']
  ds=[acc(q['POSITION']).astype(float) for q in p.get('targets',[])]
  check(all(d.shape==V.shape and np.isfinite(d).all()for d in ds),'native morph array')
  parts.append({'name':names[i],'material':mat,'P':V,'F':F,'d':ds})
 return parts,morphs,j

def combine(parts):
 V=[];F=[];ids=[];off=0
 for i,p in enumerate(parts):
  V.append(p['P']);F.append(p['F']+off);ids.append(np.full(len(p['F']),i,int));off+=len(p['P'])
 return np.vstack(V),np.vstack(F),np.concatenate(ids)
def section(P,F,y):
 T=P[F];d=T[:,:,1]-y;out=[]
 for i in range(3):
  k=(i+1)%3;q=((d[:,i]<=0)&(d[:,k]>=0)|(d[:,i]>=0)&(d[:,k]<=0))&(d[:,i]!=d[:,k])
  if q.any():
   r=-d[q,i]/(d[q,k]-d[q,i]);out.append(T[q,i]+r[:,None]*(T[q,k]-T[q,i]))
 if not out:return np.empty((0,3))
 return np.concatenate(out)
def audit(P,F):
 area=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)/2
 Q,inv=np.unique(P,axis=0,return_inverse=True);I=inv[F];edges=np.sort(np.vstack([I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]]),axis=1)
 e,k=np.unique(edges,axis=0,return_counts=True);b=e[k==1]
 adj={}
 for v,w in b:
  adj.setdefault(int(v),set()).add(int(w));adj.setdefault(int(w),set()).add(int(v))
 cc=[];seen=set()
 for v in adj:
  if v in seen:continue
  s=[v];c=[];seen.add(v)
  while s:
   u=s.pop();c.append(u)
   for n in adj[u]:
    if n not in seen:seen.add(n);s.append(n)
  p=Q[c];cc.append({'vertices':len(c),'cycle':all(len(adj[x])==2 for x in c),'mean_m':p.mean(0).tolist(),'span_mm':(np.ptp(p,axis=0)*1000).tolist()})
 return {'V':len(P),'T':len(F),'exactPhysicalV':len(Q),'areaZeroOrBelow1e-14m2':int((area<=1e-14).sum()),'minArea_m2':float(area.min()),'nonmanifoldEdgesExactWeld':int((k>2).sum()),'boundaryComponentsExactWeld':cc}
def mask_iou(a,b):
 d=(a|b).sum();return float((a&b).sum()/d)if d else None
def centroid(m):
 y,x=np.nonzero(m)
 if not len(x):return None
 return np.array([np.mean(x)+.5,np.mean(y)+.5])
def edgeboth(a,b):
 ca=a&~binary_erosion(a);cb=b&~binary_erosion(b)
 if not ca.any() or not cb.any():return None
 return pct(np.r_[distance_transform_edt(~cb)[ca],distance_transform_edt(~ca)[cb]])
def evaluate():
 t=time.monotonic()
 lock=json.loads((ROOT/'receipts/candidate-freeze.json').read_text());check(all(sha(ROOT/'candidate'/p)==h for p,h in lock['files'].items()),'candidate freeze')
 rec=json.loads((ROOT/'train/receipt.json').read_text());job=json.loads((ROOT/'train/Job.json').read_text())
 check(sha(ROOT/'held/evaluator-private.npz')==rec['evaluatorSHA'],'original source evaluator file')
 v=np.load(ROOT/'held/evaluator-private.npz',allow_pickle=False);SP,SF,SO=v['P'],v['F'],v['owner']
 check(len(SF)==9854 and len(SO)==len(SF),'exact owner scope')
 parts,morphs,asset=glb(ROOT/'candidate/Fit.glb',ROOT/'candidate/Fit.obj')
 main=next(p for p in parts if p['name']=='Surface');F=main['F']
 cam0=rec['train']['0']['camera'];target=np.array(cam0['target_m']);S=cam0['pixels_per_metre_at_target'];span=cam0['picture_height_m'];pt=job['points'];ox=(pt['left'][0]+pt['right'][0])/2;oy=(pt['left'][1]+pt['right'][1])/2;W=(pt['right'][0]-pt['left'][0])/2
 check(pt['left'][1]==pt['right'][1] and W>0,'same upright scale')
 factor=W/(S*.075);xyz0=section(main['P'],F,0.)
 check(len(xyz0)>0,'generated profile bridge section')
 bridge=float(xyz0[:,2].max());sz=target[2]+(240-job['profile'][0][0])/S
 offset=np.array([target[0]+(ox-240)/S,target[1]+(240-oy)/S,sz-bridge*factor])
 # Gauge uses training projection and documented .075m per W; no held fitting.
 topology=[];physical=[]
 for p in parts:
  A=audit(p['P'],p['F']);A.update(name=p['name'],material=p['material']);topology.append(A)
  physical.append({**p,'P':p['P']*factor+offset})
 cp,cf,cid=combine(physical);names=[p['name']for p in physical];surface_id=names.index('Surface')
 cfskin=cf[cid==surface_id];sfskin=SF[SO==0]
 # Match anatomy of lower facial visible contour; exclude observed native ears,
 # posterior source and all optics from skin-only depth metric.
 csface=np.isin(cid,[i for i,n in enumerate(names)if n=='Surface'or n.startswith(('Sclera','Iris','Pupil','Catchlight'))])
 ssface=np.isin(SO,[0,12,13,26,28])
 pskin=next(p for p in physical if p['name']=='Surface')
 H=pt['chin'][1]-oy;groups={'cheek':(.05,.28),'nasal':(.28,.45),'jaw':(.50,.85),'chin':(.86,.97)}
 levels={n:np.arange(int(np.ceil(oy+a*H)),int(np.floor(oy+b*H))+1,3) for n,(a,b)in groups.items()}
 def curve(P,F,C,rows,which):
  r=[]
  for yy in rows:
   y=target[1]+(240-(yy+.5))/S;q=section(P,F,y)
   if not len(q):r.append(float('nan'));continue
   x=C(q)[:,0];r.append(float(x.min()if which=='left' else x.max()))
  return np.array(r)
 results=[];pictures=[]
 for yaw in [0,90,-30,30,-60,60,-90]:
  C=Camera(target,span,yaw,0,(480,480));sx=C(SP);cx=C(cp)
  sh,_,sd=raster(sx,SF,(480,480));ch,_,cd=raster(cx,cf,(480,480))
  sm0=np.zeros(sh.shape,dtype=int)-1;cm0=np.zeros(ch.shape,dtype=int)-1
  sm0[sh>=0]=SO[sh[sh>=0]];cm0[ch>=0]=cid[ch[ch>=0]]
  ss,_,ssd=raster(sx,SF[ssface],(480,480));cs,_,csd=raster(cx,cf[csface],(480,480));sm=ss>=0;cm=cs>=0
  Y,X=np.indices(sm.shape);roi=(Y>=oy)&(Y<=pt['chin'][1]+2)
  # Compare projected contour extrema in actual analytic sections (not jagged pixel mask stairs).
  which=['left','right']if abs(yaw)<=30 else ['left'if yaw>0 else 'right']
  curves={}
  for g,rows in levels.items():
   for edge in which:
    ar=curve(SP,sfskin,C,rows,edge);br=curve(cp,cfskin,C,rows,edge)
    ok=np.isfinite(ar)&np.isfinite(br);dr=br[ok]-ar[ok]
    def turns(r):
     d=np.diff(r);dt=np.diff(rows);return np.degrees(np.diff(np.arctan2(d,dt)))
    same=np.array([ok[i:i+3].all()for i in range(max(0,len(ok)-2))],dtype=bool)
    ta,tb=turns(ar),turns(br)
    def reversal(q):return float(np.abs(q).sum()-abs(q.sum())) if len(q) else None
    curves[g+'.'+edge]={'measuredRows':rows.tolist(),'common':int(ok.sum()),'missing':int((~ok).sum()),'sourceContourPx':[float(x) if np.isfinite(x) else None for x in ar],'candidateContourPx':[float(x) if np.isfinite(x) else None for x in br],
      'signedErrorPx':pct(dr),'turnErrorDeg':pct((tb-ta)[same]),'sourceSlopeReversalDeg':reversal(ta[same]),'candidateSlopeReversalDeg':reversal(tb[same])}
  # Native visible actual skin owner only, restricted central half-width below brow
  # in camera space. Do not claim hidden depth from missing source.
  zroi=(Y>=oy-.12*H)&(Y<=oy+.88*H)&(abs(X+.5-ox)<=.58*W)
  zsource=(sm0==0)&zroi;zcommon=zsource&(cm0==surface_id)
  depth={'sourceVisiblePixels':int(zsource.sum()),'candidateCommonPixels':int(zcommon.sum()),'coverage':float(zcommon.sum()/max(zsource.sum(),1)),'signedNearErrorMM':pct((cd[zcommon]-sd[zcommon])*1000)}
  sourceIris=np.isin(sm0,[12,13,26,28]);candIris=np.isin(cm0,[i for i,n in enumerate(names)if n.startswith(('Iris','Pupil','Catchlight'))])
  optics={'irisUnionIoU':mask_iou(sourceIris,candIris),'sourceVisiblePixels':int(sourceIris.sum()),'candidateVisiblePixels':int(candIris.sum()),'centerErrorPx':None}
  a,b=centroid(sourceIris),centroid(candIris)
  if a is not None and b is not None:optics['centerErrorPx']=float(np.linalg.norm(a-b))
  if yaw==0:
   # Separate source actual right eye aperture from iris identity.
   aptsrc=np.asarray(Image.open(ROOT/'train/0-aperture-observed.png'))>0
   aptcand=np.isin(cm0,[i for i,n in enumerate(names)if n.startswith(('Sclera','Iris','Pupil','Catchlight'))])&(X>=240)
   optics['rightActualVisiblePigmentOwnerApertureIoU']=mask_iou(aptsrc,aptcand)
  results.append({'yaw':yaw,'train':yaw in [0,90],'nativeWholeAnteriorMaskIoUDescriptive':mask_iou(sm,cm),'lowerBandMaskIoUDescriptive':mask_iou(sm&roi,cm&roi),'lowerBandBoundarySymmetricPx':edgeboth(sm&roi,cm&roi),'sectionCurves':curves,'centralVisibleSkinDepth':depth,'opticalIdentity':optics})
  A=Image.fromarray(clay(SP,SF,sh,C));B=Image.fromarray(clay(cp,cf,ch,C));diff=np.full((*sm.shape,3),255,np.uint8);diff[sm&cm]=[205,205,205];diff[sm&~cm]=[231,70,66];diff[~sm&cm]=[80,130,231]
  pictures.append((yaw,A,B,Image.fromarray(diff)))
 rj=json.loads((ROOT/'candidate/Report.json').read_text())
 # Scope gates fixed before candidate. No source recovery or full art approval from one case.
 held=[r for r in results if not r['train']]
 gates={}
 gates['technicalNativeArraysFinite']=True
 gates['sourceApertureIoUAtLeast0p80']=results[0]['opticalIdentity']['rightActualVisiblePigmentOwnerApertureIoU']>=.8
 gates['heldAllRegionOutlineRMS5pxP95_10Max15']=all(q['missing']==0 and q['signedErrorPx'] is not None and q['signedErrorPx']['rms']<=5 and q['signedErrorPx']['p95Abs']<=10 and q['signedErrorPx']['maxAbs']<=15 for r in held for q in r['sectionCurves'].values())
 gates['heldCommonVisibleSkinCoverage90P95Depth4mm']=all(r['centralVisibleSkinDepth']['coverage']>=.90 and r['centralVisibleSkinDepth']['signedNearErrorMM'] is not None and r['centralVisibleSkinDepth']['signedNearErrorMM']['p95Abs']<=4 for r in held)
 result={'candidateSHA':sha(ROOT/'candidate/Fit.glb'),'actualOriginalSourceTargetPSHA':rec['sourceTargetNativePSHA'],'priorNativeDictionaryBExactTarget':True,'notFairAB':'prior e21 B used source-native author key dictionary and additional measured features, exact original target P; comparator is zero geometry reference only, no comparative causality','sourceScope':'real known partially open Sick anterior native case01; no true rear, no authored captured motion. Source white painted in skin; aperture observed only as pigment plus native iris/glint, not a true source hole.','registeredGauge':{'sourceHalfWidthPx':W,'glbToSourceUniformScale':factor,'translation_m':offset.tolist(),'profileAnchorTrainingOnly':job['profile'][0]},'nativeGLB':{'primitiveCount':len(parts),'names':names,'morphNames':morphs,'skins':len(asset.get('skins',[])),'animations':len(asset.get('animations',[])),'triangles':int(sum(len(p['F'])for p in parts)),'parts':topology},'gates':gates,'faceLabReport':rj,'views':results,'wallSec':time.monotonic()-t}
 (ROOT/'receipts/evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 # Compact actual clay/contour board, one source CC0/candidate CC BY attribution.
 cols=7;w=220;h=252;board=Image.new('RGB',(cols*w,3*h+67),'white');d=ImageDraw.Draw(board)
 d.text((7,6),'Q2/e27 | Sick CC0 actual source vs Face Lab generated geometry | matched source cameras; all results local anterior only',fill='black')
 for n,(yaw,A,B,D) in enumerate(pictures):
  for k,img in enumerate([A,B,D]):
   board.paste(img.resize((w,w),Image.Resampling.LANCZOS),(n*w,k*h+33))
  d.text((n*w+5,255),f'{yaw:+}° '+('fit'if yaw in [0,90]else 'HELD')+' source / exact prior B',fill='black')
  d.text((n*w+5,507),'Face Lab candidate / clay',fill='black')
  d.text((n*w+5,759),'red=source only / blue=fit only',fill='black')
 d.text((7,3*h+35),'Source Sick by MITUBASINA (CC0); Face Lab by toyxyz · CC BY 4.0 assets; fitted to fixed source observations. No full skull or rig claim.',fill='black')
 board.save(ROOT/'receipts/board.jpg',quality=90)
 print(json.dumps({'gates':gates,'T':result['nativeGLB']['triangles'],'morphs':morphs,'wallSec':result['wallSec'],'scope':'anterior'},indent=2))
if __name__=='__main__':evaluate()

