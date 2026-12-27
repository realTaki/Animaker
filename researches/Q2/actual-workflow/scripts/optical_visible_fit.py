"""Actual existing HJT part4 visible masks only, 2D plane vs shallow curve.
Private known-3D study; no raw source geometry or held observations in fit.
"""
from pathlib import Path
import os
import sys,json,hashlib,time
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from isolated_optical_design import *
D=Path(__file__).parent;R=Path(os.environ['ANIMAKER_Q2_TRUTH'])
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
drp=R/'dense_face_bare_chain/dense-camera-receipt.json';dr=json.loads(drp.read_text())
f=json.loads((D/'dense-track-prefit-frozen.json').read_text());assert f['sourceCameraReceiptSHA']==sha(drp)
O={};END=[-90,-45,45,90]
for v in dr['views']:
 a=v['yaw_deg']
 if a not in [0,*END]:continue
 q=v['observation_files']['semantic_label'];assert sha(R/q['file'])==q['sha256']
 sem=np.array(Image.open(R/q['file']));lab,n=nd.label(sem==4,np.ones((3,3),bool));cs=f['observedCenterTrace'][str(a)]
 ids=[k for k in range(1,n+1)if (lab==k).sum()>=8];used=set()
 for i,c in enumerate(cs):
  l=np.zeros_like(lab,bool)
  if c is not None:
   k=min(ids,key=lambda k:np.linalg.norm(np.array(nd.center_of_mass(lab>0,lab,k)[::-1])-c));assert k not in used;used.add(k);l=lab==k
  O.setdefault(i,{})[a]=l
 assert set(ids)==used
# Same front-derived broad prior as H2; no source P/I, world coordinates or
# source depth. Pixel size is from actual frozen cameras.
zprior=f['genericInitialZPx'];meshes={};reports={};zmodels={}
for i in [0,1]:
 p,t,m=boundary_mesh(O[i][0]);meshes[i]=(p,t);reports[i]={'frontMesh':m};zmodels[i]={'flat':np.full(len(p),zprior)}
 for name in ['plane','quadratic']:
  d,meta,c,r=fit_depth(O[i][0],O[i],END,name,zprior);reports[i][name]=meta
  if d is not None:zmodels[i][name]=zprior+feature(p,c,r,name)@d
prefit={'scope':'Actual source visible EyeStar part4 semantic labels in ordinary private rendered scene; learned segmentation not demonstrated. Component identities from previously observed 2D positions. Actual occlusion unknown in fit; missing/grazing/different topology rows skipped. Fit 2D epipolar rows only, plane 3 parameters or shallow quadratic6 per eye, same independent triangulated front contour. Neither true source depth/geometry nor held observations read.','cameraReceiptSHA':sha(drp),'training':[0,*END],'heldExcluded':dr['excluded_true_holdout'],'frontChart':reports,'candidates':{name:[{'frontXY':meshes[i][0].tolist(),'faces':meshes[i][1].tolist(),'z':zmodels[i][name].tolist()}for i in [0,1]]for name in ['flat','plane','quadratic']if all(name in zmodels[i]for i in [0,1])}}
fp=D/'optical-visible-prefit.json';fp.write_text(json.dumps(prefit,indent=2));prefitSHA=sha(fp);print('frozen',prefitSHA,flush=True)
# Actual held and GT only after candidates frozen.
src=Path(__file__).with_name('visible_hull.py').read_text().split('# Validate raster and camera')[0]
exec(src,globals())
held=[load(q)for k in ['held_yaw','held_elevation']for q in receipt['groups'][k]['face_bare']]
# Keep original other actual parts as exact evaluation-only occluders;
# not candidate and are never exported with independent reconstructed eyes.
other=I[(Part<=6)&(Part!=4)];occ=[zrender(P,other,q['yaw'],q['pitch'])for q in held]
def eval_eye(p,t,views,occluders):
 near=vtkImplicitPolyDataDistance();near.SetInput(polydata(p,t));rows=[];allD=[];allE=[]
 for k,r in enumerate(views):
  z=zrender(p,t,r['yaw'],r['pitch']);o=occluders[k];pred=np.isfinite(z)&(~np.isfinite(o)|(z>o+1e-5))
  gt=r['part']==4;inter=pred&gt;union=pred|gt
  yy,xx=np.nonzero(gt);ids=np.random.default_rng(520+k).choice(len(xx),min(256,len(xx)),replace=False);x=xx[ids];y=yy[ids]
  mat,d=basis(r['yaw'],r['pitch']);q=(x+.5-320)[:,None]*mat[0,:3]+(y+.5-320)[:,None]*mat[1,:3]+r['depth'][y,x,None]*d
  dd=np.array([abs(near.EvaluateFunction(v))/scale*1000 for v in q]);e=(z[inter]-r['depth'][inter])/scale*1000;allD.extend(dd.tolist());allE.extend(e.tolist())
  rows.append(dict(yaw=r['yaw'],pitch=r['pitch'],gtVisiblePixels=int(gt.sum()),candidateVisiblePixels=int(pred.sum()),trueCommon=int(inter.sum()),semanticIoU=float(inter.sum()/union.sum())if union.any()else None,trueCoverage=float(inter.sum()/gt.sum())if gt.any()else None,commonDepthMAEMm=float(np.mean(abs(e)))if len(e)else None,commonDepthBiasMm=float(e.mean())if len(e)else None,directedVisibleNearestMeanMm=float(dd.mean())if len(dd)else None))
 return {'summary':{k:(float(np.mean(v))if (v:=[r[k]for r in rows if r[k]is not None])else None)for k in ['semanticIoU','trueCoverage','commonDepthMAEMm','commonDepthBiasMm']},'trueVisibleNearestMm':{'samples':len(allD),'mean':float(np.mean(allD)),'p95':float(np.quantile(allD,.95))},'perView':rows}
models={}
for name,v in prefit['candidates'].items():
 P0=[];F0=[];individual=[];off=0
 for i,q in enumerate(v):
  pp=np.c_[q['frontXY'],q['z']];t=np.array(q['faces'])
  pp,t,h=glb_roundtrip(D/f'optical-visible-{name}-{i}.glb',pp,t,scale)
  P0.append(pp);F0.append(t+off);off+=len(pp);individual.append({'sha':h,'topology':topology(pp,t)})
 # ordinary GLB combined primitive for independent readback; constituent
 # files preserve each independently generated physical optical object.
 pp,t,h=glb_roundtrip(D/f'optical-visible-{name}-combined.glb',np.vstack(P0),np.vstack(F0),scale)
 models[name]={'sha':h,'individualParts':individual,'geometry':topology(pp,t),'heldScene':eval_eye(pp,t,held,occ)}
 print(name,models[name]['geometry'],models[name]['heldScene']['summary'],models[name]['heldScene']['trueVisibleNearestMm'],flush=True)
report={'scope':prefit['scope']+' True known geometry/depth 11 held evaluated only after prefit freeze with actual source other parts as evaluation-only fixed occluders. Candidate two independent optical patches only, not iris glints or eyelids or head. No game source geometry in candidate; private no release.','prefitSHA':prefitSHA,'fit':reports,'models':models}
o=D/'private-optical-visible-results.json';o.write_text(json.dumps(report,indent=2,allow_nan=False));print('receipt',sha(o),flush=True)
