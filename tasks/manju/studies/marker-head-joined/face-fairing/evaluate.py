"""Actual frozen role GLB geometry and held fixed-camera readback. No refit."""
import argparse,ast,copy,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion,binary_fill_holes,binary_dilation,distance_transform_edt
from common import *
from fit import envelope
D=Path(__file__).resolve().parent
def get_renderer(p):
 # Exactly reuse only the authorized prior pure raster functions, not unrelated role imports.
 tree=ast.parse(Path(p).read_text());names={'u','project','raster','edge','metrics'}
 mod=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
 g=dict(np=np,W=310,H=400,binary_erosion=binary_erosion,distance_transform_edt=distance_transform_edt)
 exec(compile(mod,'<exact previous actual raster functions>','exec'),g);assert names<=set(g);return g
def mask_valid(pre,yaw,cam):
 y,x=np.mgrid[:400,:310];hh=(y-pre['crown_common_raw_crop_y']/2)/260
 common=(hh>=3/520)&(hh<(520-2)/520)
 v=common.copy();ear=(hh>=.55)&(hh<=.84);t=abs((yaw+180)%360-180)
 if t<28 or t>152:v&=~ear
 elif t<66 or t>120:v&=~(ear&((x>cam['centerX']) if yaw%360<180 else (x<cam['centerX'])))
 return {'ear_omitted':v,'all_observable_down_to_chin':common}
def wire(P,E,depth,cam,project):
 q,z,_=project(P,cam);mask=np.zeros(depth.shape,bool);height,width=depth.shape
 for i,j in E:
  d=q[j]-q[i];n=max(2,int(np.linalg.norm(d)*3)+1);s=np.linspace(0,1,n)
  u=q[i]+s[:,None]*d;zz=z[i]+s*(z[j]-z[i]);x=np.floor(u[:,0]).astype(int);y=np.floor(u[:,1]).astype(int)
  valid=(x>=0)&(x<width)&(y>=0)&(y<height);x=x[valid];y=y[valid];zz=zz[valid]
  visible=np.isfinite(depth[y,x])&(zz>=depth[y,x]-.004);mask[y[visible],x[visible]]=True
 return mask
def stat(z):
 return {'count':len(z),'p50Degrees':float(np.median(z)),'p95Degrees':float(np.percentile(z,95)),'maxDegrees':float(z.max()),'above30':int((z>30).sum())}
def board(path,tiles,rows,frames,labels):
 W=258;H=333;G=25;im=Image.new('RGB',(W*len(frames),62+len(labels)*(H+G)+38),'#f8f6f0');d=ImageDraw.Draw(im);font=lambda s:ImageFont.load_default(size=s)
 d.text((8,6),'Manju | same real marker-camera carrier, one localized depth fairing',font=font(25),fill='#12263e')
 for j,f in enumerate(frames):
  r=rows[f];d.text((j*W+7,39),f'f{f:03} | {r["yaw"]:+.1f}° | {r["split"]}',font=font(15),fill='#12263e')
 for i,label in enumerate(labels):
  y=63+i*(H+G);d.text((8,y+2),label,font=font(18),fill='#12263e')
  for j,f in enumerate(frames):im.paste(Image.fromarray(tiles[f][i]).resize((W,H),Image.Resampling.LANCZOS),(j*W,y+G))
 d.text((8,im.height-23),'Same actual standard GLB geometry readback and common world light. No new source/pose fit; eye/ear apertures absent. Art judged separately.',font=font(15),fill='#12263e')
 im.save(path,quality=90,subsampling=0)
def main():
 pa=argparse.ArgumentParser();pa.add_argument('--input',type=Path,required=True);pa.add_argument('--preflight',type=Path,required=True);pa.add_argument('--acquisition',type=Path,required=True);pa.add_argument('--baseline-eval',type=Path,required=True);pa.add_argument('--renderer',type=Path,required=True);pa.add_argument('--qa-dir',type=Path,required=True);pa.add_argument('--out',type=Path,required=True);a=pa.parse_args()
 p=json.loads((D/'protocol.json').read_text());freeze=json.loads((a.out/'candidate-freeze.json').read_text())
 for name,h in freeze['files'].items():assert sha(a.out/name)==h,name
 lock=json.loads((a.out/'fit-lock.json').read_text())
 for name,h in lock['sourceHashes'].items():assert sha(D/name)==h,name
 for k,q in [('glb',a.input),('preflight',a.preflight),('acquisitionEvaluationOnly',a.acquisition),('baselineEvaluation',a.baseline_eval),('renderer',a.renderer),('strictGate',a.qa_dir/'strict_crossing_gate.py'),('meshReport',a.qa_dir/'mesh_report.py')]:assert sha(q)==p['input'][k],k
 pre=json.loads(a.preflight.read_text());base=json.loads(a.baseline_eval.read_text());ac=np.load(a.acquisition);receipt=json.loads((a.out/'fit-receipt.json').read_text());assert not (a.out/'result.json').exists()
 baseline=a.input;candidate=a.out/'candidate-fair.glb';j,b,P,F,N,UV=decode(baseline);j1,b1,Q,G,O,UV1=decode(candidate)
 assert np.array_equal(F,G) and np.array_equal(UV,UV1) and np.array_equal(P[:,:2],Q[:,:2])
 j0=copy.deepcopy(j);z=copy.deepcopy(j1)
 for x in (j0,z):
  for key in ('min','max'):x['accessors'][0].pop(key,None)
 assert j0==z
 # Verify binary changes restricted to the two permissible physical attributes.
 bb=bytearray(b1);accessor(j1,bb,0)[:]=P;accessor(j1,bb,1)[:]=N;assert bytes(bb)==b
 w,iv,f=weld(P,F);w1=np.empty_like(w);w1[iv]=Q;assert np.array_equal(w1[iv].astype(np.float32),Q) and len(np.unique(Q,axis=0))==len(w)
 C,A,fn=normals(w,f);C1,A1,fn1=normals(w1,f);E,adj=edges(f);mid=w[E].mean(1);move=np.any(w1!=w,axis=1);en=envelope(w)>0
 assert np.array_equal(Q[~en[iv]],P[~en[iv]])
 touched=np.zeros(len(w),bool);touchFaces=move[f].any(1);touched[np.unique(f[touchFaces])]=True
 exactN=bool(np.array_equal(O[~touched[iv]],N[~touched[iv]]))
 oldAngle=np.degrees(np.arccos(np.clip(np.sum(fn[adj[:,0]]*fn[adj[:,1]],axis=1),-1,1)));newAngle=np.degrees(np.arccos(np.clip(np.sum(fn1[adj[:,0]]*fn1[adj[:,1]],axis=1),-1,1)))
 x=np.abs(mid[:,0]);h=-mid[:,1];front=(fn[adj,2].min(1)>.25)&(mid[:,2]>.05)
 regions={'medial':front&(x>=.04)&(x<.12)&(h>=.61)&(h<.85),
  'browMedial':front&(x>=.04)&(x<.12)&(h>=.61)&(h<.69),
  'muzzleMedial':front&(x>=.04)&(x<.12)&(h>=.77)&(h<.85),
  'broad':front&(x>=.04)&(x<.33)&(h>=.53)&(h<.93),
  'supportBoundary':(en[E].sum(1)==1)|((envelope(mid)==0)&touchFaces[adj].any(1))}
 turns={k:{'old':stat(oldAngle[m]),'new':stat(newAngle[m]),'maxIncreaseDeg':float((newAngle[m]-oldAngle[m]).max()),'increasedOver15':int(((newAngle-oldAngle)[m]>15).sum())} for k,m in regions.items()}
 # Original central/profile and neck/back exact, actual material anchor readback.
 anchors=json.loads((a.out/'anchor-map-private.json').read_text())
 drift=[]
 for an in anchors:
  p0=np.asarray(an['actualWeldedIndices']);bary=np.asarray(an['barycentric']);d=bary@(w1[p0]-w[p0]);drift.append(float(np.linalg.norm(d)))
 seam0=P.reshape(73,73,3);seam1=Q.reshape(73,73,3);seamn0=N.reshape(73,73,3);seamn1=O.reshape(73,73,3)
 sys.path.insert(0,str(a.qa_dir));from mesh_report import mesh_report
 phy=mesh_report(Q,F);assert np.isfinite(O).all()
 Nunit=np.linalg.norm(O,axis=1)
 phys={'rawVertices':len(Q),'actualWeldedVertices':len(w1),'triangles':len(f),'edges':len(E),'Euler':len(w1)-len(E)+len(f),'mesh_report':phy,'maxPositionDeltaH':float(np.linalg.norm(Q.astype(float)-P,axis=1).max()),'minFacetDot':float(np.sum(fn*fn1,axis=1).min()),'minAreaRatio':float((A1/A).min()),'allX_YExact':True,'allIndicesUVMaterialMetadataExact':True,'allNonSupportPExact':True,'allOutsideIncidentFanNExact':exactN,'centralNoseChinProfilePExact':bool(np.array_equal(Q[np.abs(P[:,0])<=.015],P[np.abs(P[:,0])<=.015])),'neckBackPExact':bool(np.array_equal(Q[(-P[:,1]>=.94)|(P[:,2]<=.12)],P[(-P[:,1]>=.94)|(P[:,2]<=.12)])),'seamPositionsExactBoth':bool(np.array_equal(seam0[:,0],seam0[:,-1]) and np.array_equal(seam1[:,0],seam1[:,-1])),'seamNormalMaxDifferenceOldNew':[float(np.linalg.norm(s[:,0]-s[:,-1],axis=1).max()) for s in (seamn0,seamn1)],'normalUnitMinMax':[float(Nunit.min()),float(Nunit.max())],'actualAnchorDriftH':drift}
 gates={'physical':bool(len(w1)==5114 and len(f)==10224 and phys['Euler']==2 and phy['volume']>0 and all(phy[k]==0 for k in ('zeroArea','openEdges','overSharedEdges','wronglyTurnedEdges','folds','selfCrossings')) and exactN and phys['centralNoseChinProfilePExact'] and phys['neckBackPExact'] and phys['seamPositionsExactBoth'] and phys['seamNormalMaxDifferenceOldNew'][1]<=phys['seamNormalMaxDifferenceOldNew'][0]+1e-6 and max(drift)<=1e-6 and phys['minFacetDot']>0 and phys['maxPositionDeltaH']<=.0120001 and np.max(np.abs(Nunit-1))<1e-6),
 'medialFairing':turns['medial']['new']['p95Degrees']<=.9*turns['medial']['old']['p95Degrees'],
 'broadNoWorse':turns['broad']['new']['p95Degrees']<=turns['broad']['old']['p95Degrees']+1,
 'boundaryNoNewCliff':turns['supportBoundary']['maxIncreaseDeg']<=5.}
 print('physical',phys,'turns',turns,'gates',gates,flush=True)
 # Exactly matching earlier actual source inputs and camera. Re-render baseline
 # only on board; compare source metric readback to its independent archive.
 r=get_renderer(a.renderer);raster=r['raster'];project=r['project'];metric=r['metrics'];edgef=r['edge']
 ids={int(k):i for i,k in enumerate(ac['frames'])};boardFrames=p['evaluation']['boardFrames'];tiles={};rows={}
 # Native existing evaluated lattice, not the 30 coefficient chart or false low cage.
 k=np.arange(len(P)).reshape(73,73);wireE=[]
 for rr in range(3,72,3):
  for jj in range(72):wireE.append((k[rr,jj],k[rr,jj+1]))
 for jj in range(0,72,3):
  for rr in range(72):wireE.append((k[rr,jj],k[rr+1,jj]))
 wireE=np.asarray(wireE)
 for record in base['marker_rows']:
  fr=record['frame'];i=ids[fr];yaw=float(record['yaw']);cam=fixed_camera(pre,yaw)
  assert abs(cam['centerX']-record['centerX'])<1e-10 and abs(cam['centerY']-record['centerY'])<1e-10 and hashlib.sha256(ac['mask'][i].tobytes()).hexdigest()==record['raw_source_mask_sha256']
  src=np.asarray(Image.fromarray(ac['rgb'][i]).resize((310,400),Image.Resampling.LANCZOS));mask=np.asarray(Image.fromarray(ac['mask'][i]).resize((310,400),Image.Resampling.NEAREST))>0
  valid=mask_valid(pre,yaw,cam);cl,m,depth,_=raster(Q.astype(float)*(260/264),F,O.astype(float),cam);m=binary_fill_holes(m)
  old=record['arms']['marker-new'];now={key:metric(mask,m,v) for key,v in valid.items()}
  rows[fr]={'frame':fr,'yaw':yaw,'split':record['split'],'cameraQualified':record['cameraQualified'],'baseline':old,'candidate':now}
  if fr in boardFrames:
   cl0,m0,d0,_=raster(P.astype(float)*(260/264),F,N.astype(float),cam);m0=binary_fill_holes(m0)
   assert {key:metric(mask,m0,v) for key,v in valid.items()}==old,(fr,'baseline mismatch')
   wm=wire(Q.astype(float)*(260/264),wireE,depth,cam,project)
   over=(src*.66+255*.34).astype(np.uint8);over[wm]=[20,146,215]
   # Actual anchor reprojections only in f0, never claim target depth.
   if fr==0:
    im=Image.fromarray(over);dd=ImageDraw.Draw(im)
    for an in anchors:
     pts=np.asarray(an['actualWeldedIndices']);a0=np.asarray(an['barycentric'])@w1[pts];xy,_,_=project(a0[None,:]*(260/264),cam);xx,yy=xy[0];dd.ellipse((xx-3,yy-3,xx+3,yy+3),fill='#a52c9b')
    over=np.asarray(im)
   comp=(src*.52+255*.48).astype(np.uint8);roi=valid['ear_omitted'];comp[binary_dilation(edgef(mask)&roi)]=[220,35,40];comp[edgef(m0)&roi]=[228,155,0];comp[edgef(m)&roi]=[0,170,215]
   tiles[fr]=[src,cl0,cl,over,comp]
  print('frame',fr,record['split'],round(old['ear_omitted']['symmetricContourPx'],4),round(now['ear_omitted']['symmetricContourPx'],4),flush=True)
 means={}
 for split in ('train','shape-only-held'):
  q=[r for r in rows.values() if r['split']==split and r['cameraQualified']]
  means[split]={arm:{k:{statistic:float(np.mean([v[arm][k][statistic] for v in q])) for statistic in ('symmetricContourPx','iouObservedROI')} for k in ('ear_omitted','all_observable_down_to_chin')} for arm in ('baseline','candidate')}
  means[split]['count']=len(q)
 h0=means['shape-only-held'];hq=[r for r in rows.values() if r['split']=='shape-only-held' and r['cameraQualified']];worst=max(r['candidate'][k]['symmetricContourPx']-r['baseline'][k]['symmetricContourPx'] for r in hq for k in ('ear_omitted','all_observable_down_to_chin'))
 gates['heldSilhouette']=bool(worst<=.75 and all(h0['candidate'][k]['symmetricContourPx']<=h0['baseline'][k]['symmetricContourPx']+.15 and h0['candidate'][k]['iouObservedROI']>=h0['baseline'][k]['iouObservedROI']-.002 for k in ('ear_omitted','all_observable_down_to_chin')))
 labels=['Actual AI source (same historical camera)','Original actual marker carrier | common clay','Candidate actual fairing | common clay','Actual visible native lattice + source (purple: actual pinned f000 proxies)','Source red / original gold / candidate cyan | ear-omitted contour']
 board(a.out/'actual-comparison.jpg',tiles,rows,boardFrames,labels)
 result={'scope':'One locked physical local fairing, same previously observed actual AI source and existing fixed marker registration; no hidden target 3D. Existing baseline readback exact camera/source and re-render verified on all six board views. No art verdict from numerical gates.','fit':receipt,'physical':phys,'edgeAngles':turns,'means':means,'heldWorstContourIncreasePx':float(worst),'gate':gates,'allNumericPass':all(gates.values()),'rows':list(rows.values()),'boardSHA256':sha(a.out/'actual-comparison.jpg')}
 dump(a.out/'result.json',result);print('RESULT',means,gates,flush=True)
if __name__=='__main__':main()
