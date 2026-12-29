"""Matched native author eye-bone rotation vs same eyelid co-function; locked one diagnostic evaluation."""
from pathlib import Path
import sys,zipfile,collections,hashlib,json,time,subprocess,numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');S=Path('${ANIMAKE_AUTHORIZED_NATIVE_SOURCE_ROOT}');sys.path[:0]=[str(S),str(R)]
from donor_probe import FBX,text,components
from alpha_model import Head,composite_fast
from base.qa.render_views import Camera,raster
from base.qa.strict_crossing_gate import exact
HELD=(-60,-30,0,30,60);N=512;OPTICS=(12,13,20,21,26,28,30,31,32,35,36,37,38,39,40);EYES=('Eye_L','Eye_R')
SHA=lambda b:hashlib.sha256(b).hexdigest()
hf=lambda p:SHA(Path(p).read_bytes())
ah=lambda a:SHA(np.ascontiguousarray(a).tobytes())
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def load_rig(raw):
 f=FBX(raw);objs={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};c=collections.defaultdict(list);p=collections.defaultdict(list)
 for n in f.tree('Connections').kids:
  if n.name=='C'and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):c[n.props[2]].append(n.props[1]);p[n.props[1]].append(n.props[2])
 def kids(i,k,s=None):return [objs[j]for j in c[i]if j in objs and objs[j].name==k and(s is None or text(objs[j].props[2])==s)]
 m=next(x for x in objs.values()if x.name=='Model'and text(x.props[1])=='Body');g=kids(m.props[0],'Geometry','Mesh')[0];s=kids(g.props[0],'Deformer','Skin')[0];cl=kids(s.props[0],'Deformer','Cluster');info={};W=[]
 for z in cl:
  b=kids(z.props[0],'Model')[0];name=text(b.props[1]);M=z.value('TransformLink').reshape(4,4).T;ix=z.value('Indexes');v=z.value('Weights');w=np.zeros(10286)
  if ix is not None and v is not None:w[ix]=v
  info[name]={'B':M,'W':w,'clusterIDXHash':ah(ix)if ix is not None else None,'rawClusterWeightHash':ah(v)if v is not None else None,'actualParent':next((text(objs[j].props[1])for j in p[b.props[0]]if j in objs and objs[j].name=='Model'),None)}
  W.append(w)
 assert len(info)==len(cl)and np.all(np.sum(W,axis=0)==1)and np.min(W)>=0
 return info
def skins(p,rig,rc):
 Q=p.copy();ref=np.diag([-1.,1.,1.]);trs={}
 for eye in EYES:
  u=rig[eye];w=u['W'];B=u['B'];H=rig['Head']['B'];L=np.linalg.inv(H)@B;R=ref@Rotation.from_quat(rc[eye]['sourceLocalXYZW']).as_matrix()@ref;L1=L.copy();L1[:3,:3]=L[:3,:3]@R;M=H@L1@np.linalg.inv(B);s=w>0
  assert int(s.sum())==230 and np.all(w[s]==1) and u['actualParent']=='Head'
  Q[s]=p[s]@M[:3,:3].T+M[:3,3]
  trs[eye]={'actualNativeSkinMatrixSHA':ah(M),'actualNativeTransformDeterminant':float(np.linalg.det(M[:3,:3])),'actualNativeSourceRigidMatrixOrthogonalityResidual':float(np.max(abs(M[:3,:3].T@M[:3,:3]-np.eye(3))))}
 return Q,trs
def phys(P,F,sel):
 x=exact(P,F,sel);z=P[F];a=np.linalg.norm(np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]),axis=1)
 return {'strict':set(map(tuple,x.tolist())),'degenerate':set(map(int,np.flatnonzero((a<=1e-14)&sel)))}
def pairpart(x,eyeT):
 y=np.array(sorted(x),int).reshape(-1,2);a=eyeT[y].sum(1)
 return {'eyeVsOther':int((a==1).sum()),'bothEye':int((a==2).sum()),'neitherEye':int((a==0).sum())}
def visibility(h,P,y):
 xy=Camera(h.center,h.span,y,0,(N,N))(P);h0,_,_=raster(xy,h.I[h.opaque],(N,N),one_sided=True);o=np.full((N,N),-1,int);ok=h0>=0;o[ok]=h.owner[h.opaque[h0[ok]]]
 a={}
 for j in (12,13):
  ids=np.flatnonzero((h.owner==j)&(h.tm==0));assert len(ids)>0
  iso,_,_=raster(xy,h.I[ids],(N,N),one_sided=True);z=o==j;k=int(z.sum());v=int((iso>=0).sum());assert k<=v
  p=np.argwhere(z);a[str(j)]={'visibleOpaqueWinnerPixels':k,'isolatedProjectedOpaquePixels':v,'visibleFraction':k/v if v else None,'visibleCentroidXY':p.mean(0)[::-1].tolist()if k else None}
 return a
def board(out,imgs,rois,kind,rows):
 yaws=(0,30);n=245;rh=125 if kind=='eye-region'else 245;im=Image.new('RGB',(6*(n+8)+16,72+2*(rh+48)),'#eef2f7');d=ImageDraw.Draw(im);font=lambda x:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',x)
 d.text((8,8),'Actual native author vertical gaze — same eye-bone pose, matched lid ablation / '+kind,font=font(20),fill='#263849')
 for i,y in enumerate(yaws):
  for j,a in enumerate(('N','A','B')):d.text((8+(i*3+j)*(n+8),42),f'{y:+d}° '+{'N':'neutral','A':'bone only','B':'bone + source lid'}[a],font=font(14),fill='#263849')
 for i,(key,r)in enumerate(rows.items()):
  yy=72+i*(rh+48);d.text((8,yy),f"{key} | novel eye/other A {r['A']['physical']['novelStrictPartition']['eyeVsOther']} / B {r['B']['physical']['novelStrictPartition']['eyeVsOther']} | entire selected A {r['A']['physical']['strict']['new']} / B {r['B']['physical']['strict']['new']}",font=font(15),fill='#263849')
  for j,y in enumerate(yaws):
   for k,a in enumerate(('N','A','B')):
    q=imgs[key,y,a];x0,y0,x1,y1=rois[str(y)];q=q[y0:y1,x0:x1]if kind=='eye-region'else q
    q=Image.fromarray(q);q.thumbnail((n,rh));im.paste(q,(8+(j*3+k)*(n+8)+(n-q.width)//2,yy+24+(rh-q.height)//2))
 fn=out/f'actual-{kind}-board.jpg';im.save(fn,quality=93);return hf(fn)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],check=True,cwd=D);start=time.monotonic();q=json.loads((D/'source-controls-qualification.json').read_text())
 h=Head();raw=None
 with zipfile.ZipFile('${ANIMAKE_AUTHORIZED_NATIVE_SOURCE_ROOT}/private/Sick_v1.1.zip')as z:raw=z.read(next(n for n in z.namelist()if n.endswith('/Sick.fbx')))
 assert SHA(raw)==q['actualOriginalFBXSHA']==h.FBXSHA
 g=h.g;P=h.P;F=h.I;rig=load_rig(raw);eyeV=np.zeros(len(P),bool);eyeGroups=[]
 for e in EYES:
  b=rig[e];assert ah(b['B'])==q['actualSourceNeutralEyeMapping'][e]['actualNativeBindSHA'];s=b['W']>0;assert not (eyeV&s).any()and s.sum()==230;eyeV|=s;eyeGroups.append(s)
 eyeT=eyeV[F].any(1);assert np.array_equal(eyeT,eyeV[F].all(1));assert not np.any(eyeGroups[0][F].any(1)&eyeGroups[1][F].any(1))
 support=eyeV.copy();sourceDS={};candidates={};freeze={}
 for st,rc in q['actualKnownSourceSelectedControls'].items():
  d=g['shapes'][rc['actualNativeLidShapeLabel']];assert ah(d)==rc['actualNativeShapeDeltaSHA']and not d[eyeV].any()
  sourceDS[st]=d;ds=np.any(d!=0,axis=1);support|=ds
  A,t=skins(P,rig,rc['sourceEyeControls']);B,u=skins(P+d,rig,rc['sourceEyeControls']);assert t==u and np.array_equal(A[eyeV],B[eyeV]) and np.array_equal(A[~eyeV],P[~eyeV]) and np.array_equal(B[~(eyeV|ds)],P[~(eyeV|ds)])
  assert np.isfinite(A).all()and np.isfinite(B).all()
  edges=np.column_stack((F[eyeT].ravel(),F[eyeT][:,[1,2,0]].ravel()));e0=np.linalg.norm(P[edges[:,0]]-P[edges[:,1]],axis=1);e1=np.linalg.norm(A[edges[:,0]]-A[edges[:,1]],axis=1);dr=float(np.max(abs(e0-e1)));assert dr<=1e-8
  candidates[st]={'A':A,'B':B}
  freeze[st]={'actualEqualEyePoseBytes':True,'actualOutsideSupportsExact':True,'nativeEyeRigidEdgeMaxResidualM':dr,'actualNativeShapeControlSupportV':int(ds.sum()),'nativeActualEyeV':int(eyeV.sum()),'nativeEyeTransforms':t,'actualMaxBoneOnlyMotionMM':float(np.linalg.norm(A-P,axis=1).max()*1e3),'actualMaxFullLidMotionMM':float(np.linalg.norm(B-A,axis=1).max()*1e3),'actualLidOnlyDPSHA':ah(d),'candidatePoses':{}}
 sel=support[F].any(1)|np.isin(h.owner,OPTICS);vr=support.copy()
 for i in OPTICS:vr[h.cc[i]['rawVIndices']]=True
 rois={}
 for y in HELD:
  xy=Camera(h.center,h.span,y,0,(N,N))(P[vr])[:,:2];lo=np.maximum(np.floor(xy.min(0)-16).astype(int),0);hi=np.minimum(np.ceil(xy.max(0)+16).astype(int),N);rois[str(y)]=list(map(int,np.r_[lo,hi]))
 fd=D/'frozen';fd.mkdir(exist_ok=False)
 for st,cs in candidates.items():
  for arm,A in cs.items():
   p=fd/f'{st}-{arm}-P.npy';np.save(p,A);freeze[st]['candidatePoses'][arm]={'nativePSHA':ah(A),'actualNPYSHA':hf(p)}
 attrs={'P':ah(P),'I':ah(F),'UV':ah(h.UV),'N':ah(g['TN']),'TM':ah(h.tm),'SourceTexture':h.atlasSHA,'rawJoints':{j:{k:v for k,v in r.items()if k not in ('B','W')}|{'B':ah(r['B']),'W':ah(r['W'])}for j,r in rig.items()}}
 fr={'actualSourceFBX':h.FBXSHA,'actualFixedOriginalAttributes':attrs,'originalSourceQualificationSHA':hf(D/'source-controls-qualification.json'),'protocolSHA':hf(D/'protocol.md'),'sourceActualNativeSelectedT':int(sel.sum()),'nativeEyeRigidOriginalT':int(eyeT.sum()),'actualFixedSelectionSHA':ah(sel),'actualFixedOriginalOpticComponents':list(OPTICS),'actualFixedNativeViewROIs':rois,'actualFixedCameraCenter':h.center.tolist(),'actualFixedCameraSpan':h.span,'cases':freeze,'noCandidateViewsBeforeFreeze':True,'independentHeldTargetTruthExists':False}
 wr(fd/'freeze.json',fr);print('freezeSHA',hf(fd/'freeze.json'),flush=True)
 # All fixed source evaluation begins only after actual pose bytes freeze.
 out=D/'evaluated';out.mkdir(exist_ok=False);rgb=out/'private-rgb';rgb.mkdir();imu={};rows={};base=phys(P,F,sel);vis={}
 for y in HELD:
  f=h.fragments(P,y,N);z=composite_fast(f);fn=rgb/f'N-{y:+d}.png';Image.fromarray(z).save(fn);imu[y]=z;vis[str(y)]={'actualNativeRGBSHA':hf(fn),'iris':visibility(h,P,y),'actualAlphaStats':f['stats']}
 ims={};allqual=[]
 for st,cs in candidates.items():
  row={'fixedEyeGeometryEqual':True,'actualSourceState':freeze[st],'actualFixedPhysicalBaseline':{k:len(v)for k,v in base.items()}}
  for arm,_ in cs.items():
   p=fd/f'{st}-{arm}-P.npy';assert hf(p)==freeze[st]['candidatePoses'][arm]['actualNPYSHA'];Q=np.load(p);assert ah(Q)==freeze[st]['candidatePoses'][arm]['nativePSHA']
   q=phys(Q,F,sel);physical={k:{'sourceNeutral':len(base[k]),'actual':len(v),'new':len(v-base[k]),'missing':len(base[k]-v),'newNativeIDs':sorted(v-base[k]),'missingNativeIDs':sorted(base[k]-v)}for k,v in q.items()}
   physical.update({'actualStrictPartition':pairpart(q['strict'],eyeT),'novelStrictPartition':pairpart(q['strict']-base['strict'],eyeT)})
   views={}
   for y in HELD:
    f=h.fragments(Q,y,N);img=composite_fast(f);ims[st,y,arm]=img;ims[st,y,'N']=imu[y];fn=rgb/f'{st}-{arm}-{y:+d}.png';Image.fromarray(img).save(fn);views[str(y)]={'actualRGBSHA':hf(fn),'actualAlphaStats':f['stats'],'iris':visibility(h,Q,y)}
   row[arm]={'physical':physical,'views':views,'absolutePhysicalPass':all(physical[k]['new']==0 for k in ('strict','degenerate'))}
  eligible=[]
  for y in HELD:
   yr=str(y);a=row['A']['views'][yr];b=row['B']['views'][yr];both=[]
   for eye in ('12','13'):
    z=vis[yr]['iris'][eye];u=a['iris'][eye];v=b['iris'][eye];assert u['isolatedProjectedOpaquePixels']==v['isolatedProjectedOpaquePixels']
    if z['visibleOpaqueWinnerPixels']>=100 and min(z['isolatedProjectedOpaquePixels'],u['isolatedProjectedOpaquePixels'])>=100:
     eligible.append({'yaw':y,'iris':eye,'neutral':z['visibleFraction'],'A':u['visibleFraction'],'B':v['visibleFraction'],'BMinusA':v['visibleFraction']-u['visibleFraction']})
   x0,y0,x1,y1=rois[yr];k=ims[st,y,'A'][y0:y1,x0:x1];v=ims[st,y,'B'][y0:y1,x0:x1];delta=abs(k.astype(np.int16)-v.astype(np.int16));a['BvsALocalRGB']={'roiFixed':rois[yr],'changedPixelsGT4':int((delta.max(2)>4).sum()),'RGBL1':float(delta.mean()/255)}
  ok=len(eligible)>=3 and len([x for x in eligible if x['yaw']==0])==2;row['visibilityQualified']=bool(ok);row['eligibleNativeCameraEyeRows']=eligible
  if ok:allqual+=eligible
  rows[st]=row
  print(st,'physical', [(a,row[a]['physical']['strict']['new'], row[a]['physical']['novelStrictPartition'],row[a]['physical']['degenerate']['new'])for a in ('A','B')],'eligible',len(eligible), 'B−A',[(x['yaw'],x['iris'],round(x['BMinusA'],4))for x in eligible],flush=True)
 aa=sum(r['A']['physical']['novelStrictPartition']['eyeVsOther']for r in rows.values());bb=sum(r['B']['physical']['novelStrictPartition']['eyeVsOther']for r in rows.values());gain=1-bb/aa if aa else None
 allok=all(r['visibilityQualified']for r in rows.values());dg=float(np.mean([z['BMinusA']for z in allqual]))if allok else None;worst=min(z['BMinusA']for z in allqual)if allok else None
 gates={'newEyeOtherPairReduction20Percent':bool(gain is not None and gain>=.20),'BAllNovelPairsPerStateNonincreasing':all(r['B']['physical']['strict']['new']<=r['A']['physical']['strict']['new']for r in rows.values()),'BNoNewDegenerate':all(r['B']['physical']['degenerate']['new']==0 for r in rows.values()),'BAbsolutePassCountNoninferior':sum(r['B']['absolutePhysicalPass']for r in rows.values())>=sum(r['A']['absolutePhysicalPass']for r in rows.values()),'eligibleVisibilityBothStates':allok,'meanBVisibilityNoninferior2pp':bool(dg is not None and dg>=-.02),'worstBVisibilityNoninferior10pp':bool(worst is not None and worst>=-.10)}
 boardsha={k:board(out,ims,rois,k,rows)for k in ('full','eye-region')}
 result={'sourceOriginalNativeFBXSHA':h.FBXSHA,'actualPoseFreezeSHA':hf(fd/'freeze.json'),'nativeSourceNeutralPhysical':{k:len(v)for k,v in base.items()},'nativeSourceNeutralStrictPartition':pairpart(base['strict'],eyeT),'nativeSourceNeutralPhysicalIDs':{k:sorted(v)for k,v in base.items()},'actualNeutralNativeViewData':vis,'actualNativeStates':rows,'actualRelativeDiagnostic':{'nativeNovelEyeOtherPairOccurrences':{'A':aa,'B':bb},'relativeReduction':gain,'absolutePhysicalPassCount':{a:sum(r[a]['absolutePhysicalPass']for r in rows.values())for a in ('A','B')},'meanQualifiedBMinusAIrisVisibleFraction':dg,'worstQualifiedBMinusAIrisVisibleFraction':worst,'gates':gates,'pass':all(gates.values())},'actualBoardsSHA':boardsha,'elapsedS':time.monotonic()-start,'scope':'Same actual source original geometry and direct native author source eye-bone controls. Full original named eyelid morph applied at source endpoint as diagnostic input (not runtime interpolation); no independent target truth or SDK/importer/engine parity. Visibility is geometric opaque owner; alpha RGB separate. Source-relative static strict native pair IDs only.'}
 wr(out/'result.json',result);print('resultSHA',hf(out/'result.json'),json.dumps(result['actualRelativeDiagnostic'],indent=2))
if __name__=='__main__':main()
