"""Fit direct independent depth controls or smoothly overlapping semantic function controls.
Inputs only known donor mesh and observed target normals/profile, never target true geometry.
"""
import os
from pathlib import Path
import sys,json,time,hashlib,collections
import numpy as np
from scipy.optimize import lsq_linear
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']);sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
CENTERS=np.array([[0,.80],[0,.43],[0,.18],[-.32,.42],[.32,.42],[-.65,.72],[.65,.72],[-.65,.24],[.65,.24]])
NAMES=['nasal_bridge','nose_tip','subnasal','alar_L','alar_R','upper_cheek_L','upper_cheek_R','lower_medial_cheek_L','lower_medial_cheek_R']
def basis(P,active,taper,roi):
 u=P[active];x=2*(u[:,0]-roi[0])/(roi[1]-roi[0])-1;y=(u[:,1]-roi[2])/(roi[3]-roi[2]);v=np.c_[x,y]
 r=np.linalg.norm((v[:,None]-CENTERS[None])/np.array([.75,.60]),axis=2);phi=np.maximum(1-r,0)**4*(4*r+1);norm=phi.sum(1);w=np.divide(phi,norm[:,None],out=np.zeros_like(phi),where=norm[:,None]>0)
 assert np.all(w>=0)and w.max()<=1+1e-12
 return taper[active,None]*w,w
if __name__=='__main__':
 st=time.monotonic();O=D/'observations';obs=json.loads((O/'registration-and-observations.json').read_text());assert obs['qualified']
 p=D/'private-donor/registered-donor.npz';assert sha(p)==obs['donorInputSHA'];ds=np.load(p);P,I,active,taper=[ds[k]for k in ('P','I','active','taper')];assert active.sum()==151
 src=O/'geometric-normal-observation.npz';assert sha(src)==obs['observedRasterSha'][src.name];N0=np.load(src);N=N0['normalWorld'].astype(float);local=N0['valid']
 c0=obs['commonCamera'];c=Camera(c0['target_m'],c0['picture_height_m'],0,0,(512,512));h,b,d=raster(c(P),I,c.size,one_sided=False);incident=np.any(active[I],axis=1)
 Q=P[I][:,:,:2]*1000;MAT=np.concatenate([Q,np.ones((*Q.shape[:2],1))],axis=2);det=np.linalg.det(MAT);ok=(h>=0)&local&incident[np.maximum(h,0)]&(abs(det[np.maximum(h,0)])>1e-6)
 assert ok.sum()==obs['actualValidSharedNormalPixels']
 nc=np.bincount(h[ok],minlength=len(I));Gx=-N[:,:,0][ok]/N[:,:,2][ok];Gy=-N[:,:,1][ok]/N[:,:,2][ok];sx=np.bincount(h[ok],weights=Gx,minlength=len(I));sy=np.bincount(h[ok],weights=Gy,minlength=len(I))
 n=int(active.sum());verts=np.flatnonzero(active);ix=np.full(len(P),-1);ix[verts]=np.arange(n);rows=[];rhs=[];groups=[]
 for j in np.flatnonzero(nc):
  g=np.linalg.inv(MAT[j])[:2];target=np.array([sx[j],sy[j]])/nc[j];wt=np.sqrt(nc[j]/nc.sum());base=g@(P[I[j],2]*1000)
  for ax in range(2):
   row=np.zeros(n)
   for k,v in zip(I[j],g[ax]):
    if ix[k]>=0:row[ix[k]]+=v*wt
   rows.append(row);rhs.append((target[ax]-base[ax])*wt);groups.append('normal')
 supports=[q for q in obs['profileSupportObservations']if q['eligible']];w=np.sqrt(.5/len(supports))/2
 for a in supports:
  q=a['donorSupport'];row=np.zeros(n)
  for k,v in zip(I[q['donorTriangle']],q['bary']):
   if ix[k]>=0:row[ix[k]]+=w*v
  rows.append(row);rhs.append(w*(a['sourceObservedForwardZ']-q['donorInitialZ'])*1000);groups.append('profile')
 w=np.sqrt(.035/n)/4
 for j in range(n):
  row=np.zeros(n);row[j]=w;rows.append(row);rhs.append(0.);groups.append('L2')
 ed=sorted(set(tuple(sorted((int(a),int(b))))for t in I for a,b in zip(t,np.roll(t,-1))if active[a]or active[b]));w=np.sqrt(.15/len(ed))/2
 for a,b in ed:
  row=np.zeros(n)
  if ix[a]>=0:row[ix[a]]+=w
  if ix[b]>=0:row[ix[b]]-=w
  rows.append(row);rhs.append(0.);groups.append('edge')
 M=np.stack(rows);y=np.array(rhs);groups=np.array(groups);assert np.isfinite(M).all()and np.isfinite(y).all()
 A=np.diag(taper[active]);B,wts=basis(P,active,taper,obs['roiXYM'])
 assert B.shape==(151,9)and np.all(B>=0)and np.all(B.sum(1)<=taper[active]+1e-12)
 setup=time.monotonic()-st;out=D/'private-candidates';out.mkdir(mode=0o700,exist_ok=True)
 def obj(a):
  d=M@a-y
  return {k:float(np.sum(d[groups==k]**2))for k in ('normal','profile','L2','edge')}
 zero=obj(np.zeros(n));r={}
 for name,B0 in [('A',A),('B',B)]:
  t0=time.monotonic();H=M@B0;f=lsq_linear(H,y,bounds=(-8.,8.),method='trf',tol=1e-10,lsq_solver='exact',max_iter=100)
  achieved=B0@f.x;new=P.copy();new[active,2]+=achieved/1000;assert np.array_equal(P[~active],new[~active])and np.array_equal(P[:,:2],new[:,:2])and np.isfinite(new).all()and np.max(abs(achieved))<=8+1e-8
  vals=obj(achieved);rec={'controls':H.shape[1],'actualMatrixRank':int(np.linalg.matrix_rank(H)),'success':bool(f.success),'status':int(f.status),'optimality':float(f.optimality),'iterations':int(f.nit),'elapsedSolveSeconds':time.monotonic()-t0,'coefficientMm':f.x.tolist(),'maxPhysicalDeltaMm':float(abs(achieved).max()),'actualChangedVertices':int(np.count_nonzero(achieved)),'physicalResidualTerms':vals,'objective':sum(vals.values()),'seedObjective':sum(zero.values()),'exactOutsideAndXY':True}
  if name=='B':
   rec['semanticFunctions']=[{'name':k,'positiveSupportVertices':int((B0[:,i]>0).sum()),'maxPhysicalEffectPerUnitMm':float(B0[:,i].max()),'basisCenterROI':CENTERS[i].tolist()}for i,k in enumerate(NAMES)]
   rec['positiveNormalizedOverlapMaxRowSum']=float(wts.sum(1).max())
  r[name]=rec
  if not f.success:print(name,'fit numerical failure',rec,flush=True);continue
  np.savez(out/f'{name}.npz',P=new,I=I,active=active,deltaMm=achieved,coeff=f.x)
  rec['physicalCandidateSHA']=sha(out/f'{name}.npz');print(name,{k:v for k,v in rec.items()if k!='coefficientMm'},flush=True)
 rec={'normalPixels':int(ok.sum()),'normalFacets':int(np.count_nonzero(nc)),'physicalObjectiveRows':{k:int((groups==k).sum())for k in ('normal','profile','L2','edge')},'activeVertices':n,'observedProfileSupportRows':len(supports),'physicalEdgeCount':len(ed),'matrixSetupSeconds':setup,'seedResidual':zero,'arms':r,'elapsedFitSeconds':time.monotonic()-st,'sourceShapeInputs':'registered original Sick donor P/I, observed Akane front geometric normal raster and source profile support only'}
 (D/'fit-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
 (D/'candidate-freeze.json').write_text(json.dumps({'prefitSHA':sha(D/'prefit.sha256'),'fitReceiptSHA':sha(D/'fit-receipt.json'),'bothFitSuccess':all(r[k]['success']for k in ('A','B')),'seedSHA':sha(p),'nativeTargetTruthNotRead':True,'candidates':{k:sha(out/f'{k}.npz')for k in r if r[k]['success']}},indent=2)+'\n')
