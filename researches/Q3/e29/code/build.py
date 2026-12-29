from pathlib import Path
import os
import sys,json,hashlib,time,subprocess,math
import numpy as np
from scipy.ndimage import gaussian_filter1d
D=Path(__file__).resolve().parent;PRE=Path(os.environ['ANIMAKE_RETURN_PRIVATE_QUALIFICATION']).resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for l in (D/'prereg.sha256').read_text().splitlines():h,p=l.split('  ',1);assert sha(D/p)==h
q=json.load(open(PRE/'qualification.json'));sup=json.load(open(PRE/'support-result.json'));C0=np.array(q['source_cam']['center_m']);span=q['source_cam']['span_m'];S=q['source_cam']['S'];px=span/S;obs=np.load(PRE/'private-conditional-centrelines.npz');raw=np.load(PRE/'private-observed-paths.npz');p=raw['paths'];N=p.shape[1];j=raw['dtw_index'];axes=[(np.array([-1,0,0.]),np.array([0,1,0.])),(np.array([0,0,-1.]),np.array([0,1,0.]))];RAY=np.array([[np.cos(t),np.sin(t)]for t in np.linspace(0,2*np.pi,8,endpoint=False)])
def call(q):p=subprocess.run(['node',str(D/'operator.mjs')],input=json.dumps(q).encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True);return json.loads(p.stdout)
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-30)
def project(c,a,b):d=c-C0;return np.c_[S/2+(d@a)/px,S/2-(d@b)/px]
def poly_radius(M,lo,hi):
 mid=np.linalg.solve(M,(lo+hi)/2);N=np.vstack([M,-M]);B=np.r_[hi,-lo];d=N@RAY.T;r=np.where(d>1e-10,(B-N@mid)[:,None]/np.maximum(d,1e-10),np.inf).min(0);assert np.all(r>0)and np.isfinite(r).all();return mid,r
def interp(t,a,tt):return np.stack([np.interp(tt,t,a[:,k])for k in range(a.shape[1])],1)
F=[]
for i in range(14):
 for j0 in range(8):
  a=i*8+j0;b=i*8+(j0+1)%8;c=(i+1)*8+j0;d=(i+1)*8+(j0+1)%8;F.extend([[a,b,c],[b,d,c]])
for j0 in range(8):F.extend([[120,(j0+1)%8,j0],[121,112+j0,112+(j0+1)%8]])
F=np.asarray(F,int);assert len(F)==240
(D/'candidate-private').mkdir(exist_ok=True)
for arm in 'AB':
 begin=time.monotonic();C=obs[arm];w=obs['source_width_'+arm];T=unit(np.gradient(C,axis=0));n2=[];lifts=[];proj=[];points=[p[0],p[1]if arm=='A'else interp(np.arange(N),p[1],j)];pn=[]
 for i,(a,b)in enumerate(axes):
  v=np.c_[T@a,-(T@b)];n=unit(np.c_[-v[:,1],v[:,0]]);n2.append(n);lifts.append(n[:,0,None]*a-n[:,1,None]*b);proj.append(project(C,a,b));t0=unit(np.gradient(p[i],axis=0));n0=np.c_[-t0[:,1],t0[:,0]];pn.append(n0 if i==0 or arm=='A'else interp(np.arange(N),n0,j))
 frames=call({'op':'frames','tangents':T.tolist(),'seed':lifts[0][0].tolist()});W=np.array([x['width']for x in frames]);D0=np.array([x['depth']for x in frames]);idx=({62,63,114}if arm=='A'else{62,63,115});valid=np.array([i not in idx for i in range(N)]);assert sup['two_view_support'][arm]['rank_qualified_samples']==valid.sum()
 offsets=np.full((N,2),np.nan);radius=np.full((N,8),np.nan);dets=[]
 for y in np.flatnonzero(valid):
  M=np.array([[lifts[0][y]@W[y],lifts[0][y]@D0[y]],[lifts[1][y]@W[y],lifts[1][y]@D0[y]]]);dets.append(abs(np.linalg.det(M)));assert dets[-1]>=.20
  lo=[];hi=[]
  for i in range(2):
   # Support sign of actual observed path normal relative candidate projected tangent normal. Actual image support magnitudes as measured, no invented true depth.
   delta=float((points[i][y]-proj[i][y])@n2[i][y]);a,b=w[i,y]
   if pn[i][y]@n2[i][y]<0:a,b=b,a
   lo.append((delta-a)*px);hi.append((delta+b)*px)
  offsets[y],radius[y]=poly_radius(M,np.asarray(lo),np.asarray(hi))
 tt=np.arange(N);offsets[~valid]=interp(tt[valid],offsets[valid],tt[~valid]);radius[~valid]=interp(tt[valid],radius[valid],tt[~valid]);off=gaussian_filter1d(offsets,1.,axis=0,mode='nearest');rad=gaussian_filter1d(radius,1.,axis=0,mode='nearest')
 # Equal physical arc/curvature/width-change rule. Turn measured only on source-derived guide, not native target topology.
 length=np.linalg.norm(np.diff(C,axis=0),axis=1);angle=np.arccos(np.clip(np.sum(T[:-1]*T[1:],axis=1),-1,1));rate=length*(1+.75*angle)+.35*np.mean(abs(np.diff(rad,axis=0)),axis=1);arc=np.r_[0,np.cumsum(rate)];arc/=arc[-1];st=np.interp(np.linspace(0,1,15),arc,tt)
 Cc=interp(tt,C,st);Ts=unit(interp(tt,T,st));Ws=interp(tt,W,st);Ws=unit(Ws-Ts*np.sum(Ws*Ts,axis=1,keepdims=True));Ds=unit(np.cross(Ts,Ws));os=interp(tt,off,st);rs=interp(tt,rad,st);cen=Cc+Ws*os[:,0,None]+Ds*os[:,1,None]
 rows=[{'center':c.tolist(),'frame':{'tangent':t.tolist(),'width':u.tolist(),'depth':v.tolist()},'section':(RAY*r0[:,None]).tolist()}for c,t,u,v,r0 in zip(cen,Ts,Ws,Ds,rs)]
 rings=np.array(call({'op':'rings','rows':rows}));assert rings.shape==(15,8,3);V=np.vstack([rings.reshape(-1,3),cen[[0,-1]]]);assert len(V)==122 and np.isfinite(V).all()
 np.savez_compressed(D/f'candidate-private/{arm}.npz',P=V,F=F,conditional_centerline=C,stations=st)
 rec={'arm':arm,'native_candidate_sha256':sha(D/f'candidate-private/{arm}.npz'),'T':len(F),'V':len(V),'known_section_samples':int(valid.sum()),'unknown_interpolated_indices':sorted(idx),'min_actual_qualified_support_determinant':min(dets),'section_centroid_shift_max_mm':float(np.linalg.norm(off,axis=1).max()*1000),'max_support_radius_mm':float(rad.max()*1000),'source_curvilinear_guide_arc_mm':float(np.linalg.norm(np.diff(C,axis=0),axis=1).sum()*1000),'wall_seconds':time.monotonic()-begin,'same_source_operator_no_search':True}
 (D/f'{arm}-build.json').write_text(json.dumps(rec,indent=2));print(rec,flush=True)
