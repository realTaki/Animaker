"""TRAIN ONLY. No held pixels exist when this script runs.
Compare graph-only vs genuine beyond-tangent parametric domain on SAME
7 actual isolated Iris masks. Shared original ring topology/Five params.
"""
from pathlib import Path
import os
import sys,json,hashlib,time
import numpy as np
from PIL import Image
from isolated_optical_design import fit_depth
from wrapped_iris_model import *
D=Path(__file__).parent;R=Path(os.environ['ANIMAKER_Q2_TRUTH'])/'isolated_iris60_multiaxis'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rp=R/'train-receipt.json';seal=R/'reserved-held-roster.json';rec=json.loads(rp.read_text());reserved=json.loads(seal.read_text())
assert sha(rp)=='eb4857b457535d6e3ccc924a726797e87f28f7a2b6658cb2b8dc050733a2c08b'
assert sha(seal)==rec['held_roster_sha256']=='9f4c463b08d21144f89ddfa845fcb97e4572839f2f362274c16548b74088282d'
assert reserved['fresh_held_count']==10 and not reserved['held_overlap_history']and not reserved['held_overlap_train']
train=[(0,0),(45,0),(-45,0),(0,35),(0,-35),(135,0),(-135,0)]
assert [tuple([q['yaw_deg'],q['elevation_deg']])for q in rec['views']]==train
assert set(train).isdisjoint(set(map(tuple,reserved['held_camera_angles'])))
# Camera convention validated on synthetic normalized coordinate probes,
# not actual source geometry.
P=np.array([[0.,0.,0.],[37.,-20.,50.],[-10.,32.,-15.]])
world=np.array(rec['target'])+P[:,[0,2,1]]*np.array([1.,-1.,-1.])/rec['pixel_scale_px_per_world']
O={};maxcam=0.
for q in rec['views']:
 a=q['yaw_deg'];b=q['elevation_deg'];u,_=projection(P,a,b)
 v=world@np.array(q['orthographic_affine_2x3']).T+q['orthographic_offset_px']
 maxcam=max(maxcam,float(np.max(abs(u-v))))
 for side,p in q['instances'].items():
  f=p['observation_mask'];assert 'train/' in f['path']and sha(R/f['path'])==f['sha256']
  assert 'evaluation_only_depth_id' not in p
  m=np.array(Image.open(R/f['path']).convert('L'))>127;assert int(m.sum())==p['mask_area']
  O.setdefault(side,{})[(a,b)]=m
assert maxcam<1e-8
names=sorted(O,key=lambda k:np.where(O[k][(0,0)])[1].mean());assert len(names)==2
# Reusable true ordinary export and candidate geometry gate only (no
# source mesh, no held receipt/images). Geometry helper is role-free.
sys.path.insert(0,str(D.parent))
from vh_core import glb_roundtrip,topology
sys.path.insert(0,os.path.join(os.environ['ANIMAKER_Q2_REPO'],'base/qa'))
from strict_crossing_gate import exact
scale=float(rec['pixel_scale_px_per_world']);zprior=0.
reports={};candidates={};start=time.perf_counter()
for i,n in enumerate(names):
 o=O[n];front=o[(0,0)];center,radii,radial,phi=radial_front(front)
 # Training-only actual +/-45 anchors supply an initialization for both
 # model domains. This is not additional observations; same 7 view masks.
 init,initrep,_,_=fit_depth(front,{a:o[(a,0)]for a in [-45,45]},[-45,45],'plane',zprior)
 if init is None:init=np.array([0.,0.,0.])
 print('side',i,'initial from common 2D ±45',init.tolist(),flush=True)
 candidates[i]={};reports[i]={'instanceObservationLabel':n,'sameTrainingObservationAngles':train,'initialPlaneFromActualCommon45':initrep}
 fixedT=None
 for model,wrapped in [('front-domain',False),('wrapped-domain',True)]:
  t0=time.perf_counter()
  q,r=coordinate_search(center,radii,radial,phi,zprior,[(a,b,o[(a,b)])for a,b in train],init,wrapped)
  p,t=mesh_ring(center,radii,radial,phi,q,zprior)
  if fixedT is None:fixedT=t.copy()
  else:assert np.array_equal(t,fixedT)
  f=D/f'iris-multiaxis-{i}-{model}.glb';p,t,h=glb_roundtrip(f,p,t,scale)
  gate=topology(p,t);gate['strictSelf']=len(exact(p/scale,t,np.ones(len(t),bool)))
  rows=[]
  for a,b in train:
   mask=raster(p,t,a,b);g=o[(a,b)];rows.append(dict(yaw=a,pitch=b,truePixels=int(g.sum()),candidatePixels=int(mask.sum()),common=int(np.sum(mask&g)),maskIoU=float(np.sum(mask&g)/np.sum(mask|g))if (mask|g).any()else None,trueCoverage=float(np.sum(mask&g)/g.sum())if g.any()else None))
  reports[i][model]={**r,'actualCandidateGLBSha':h,'actualTopology':gate,'training':rows,'elapsedSeconds':time.perf_counter()-t0}
  candidates[i][model]={'xyz':p.tolist(),'faces':t.tolist(),'actualGLBSha':h}
  print('side',i,model,'elapsed',reports[i][model]['elapsedSeconds'],'objective',r['selectedTrainObjective'],'params',q.tolist(),'meanIoU',np.mean([v['maskIoU']for v in rows]),'rear',rows[-2:],gate,flush=True)
out={'scope':'Private one-source actual isolated optical base 2D masks. Matched SAME7 observations/5 params/97V168tri topology both domains. No markers, GT geometry/depth or held raster access. Front theta<=90 vs wrapped theta>90, both signed sag optimizer restarts same coordinate evaluation budget, one constrained original radial profile. Actual exported standard GLB true raster checked. No hidden source geometry copied. All candidate params retained; no evaluation-driven selection.',
 'preregisteredGate':{'wrappedRearNewHeldCoverageGainMinPP':20,'overallHeldNearestMaximumRelativeRegression':.10,'strictOtherOriginalSourceFacePairsMustStayZero':True,'sameActualTopology':True},
 'trainingCameraReceiptSHA':sha(rp),'independentFreshHeldRosterSealSHA':sha(seal),'trainingAngles':train,'freshHeldCameraOnlyAngles':reserved['held_camera_angles'],'pastCameraPairCount':reserved['history_camera_count'],'cameraAffineAgreementMaxPx':maxcam,'geometryCodeSHA':sha(D/'wrapped_iris_model.py'),'reports':reports,'candidates':candidates,'totalFitSeconds':time.perf_counter()-start}
f=D/'iris-multiaxis-joint-frozen.json';f.write_text(json.dumps(out,indent=2,allow_nan=False));print('JOINT FROZEN',sha(f),flush=True)
