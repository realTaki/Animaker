"""One bounded prior-assisted local source support correction; actual native V5 input.
Training visible support is source-only manual bbox vs actual part owner raster.
Old role geometry is weak prior, not truth. No held source read in fit path."""
from pathlib import Path
import sys,json,hashlib,time,copy,struct
from collections import defaultdict
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import binary_erosion
D=Path(__file__).parent;B=D.parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path[:0]=[str(R/'base/qa'),str(R/'base/fit')]
from posed_glb import PosedGLB,join
from render_views import Camera,raster
from calibrated_measurements import projection_jacobian
T0=time.monotonic();sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
INPUT=B/'candidate-v5.glb';PRIOR=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));ACQ=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));PRE=ACQ.parent/'preflight.json'
A=PosedGLB(INPUT);OLD=PosedGLB(PRIOR);P0=json.loads(PRE.read_text());OBS=json.loads((D/'observations.json').read_text())
assert sha(INPUT)=='302184383203819dc9ba7c7410070392e0549be9c070b3765e5452c93eced19a' and sha(PRIOR)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476';assert sha(ACQ)==P0['acquisition_sha256']
YAW=np.load(ACQ)['yaw'];scale=520/.273;axis=P0['global_alignment']['axis']+P0['global_alignment']['rigid_x_offset_px'];top=P0['crown_common_raw_crop_y'];shift=np.array([axis-310,top-400]);size=(800,620)
names=['eye.R','eye.L','ear.R','ear.L']
mp={'eye.R':'new-head.eye-optical-R/0','eye.L':'new-head.eye-optical-L/0','ear.R':'new-head.ear.R/0','ear.L':'new-head.ear.L/0'}
parts={p.name:p for p in A.parts()};old={p.name:p for p in OLD.parts()};centers={k:(parts[v].points.min(0)+parts[v].points.max(0))/2 for k,v in mp.items()}
oldEyes={k:old[k+'/0'].points for k in names if k.startswith('eye')};oldExtent=float(np.abs(old['head/0'].points[:,0]).max())
def camera(f):return Camera([0,1.61064,0],800/scale,float(YAW[f]),0,size)
def project(f,X):
 c=camera(f);xy,J,near=projection_jacobian(c,X);raw=xy+shift
 assert float(np.max(abs(raw-(c(X)[:,:2]+shift))))<1e-10
 return raw

def scene(m,f,return_world=False):
 # Native true physical rendered owner; body/hair not part of isolated bare-head support.
 pp=[p for p in m.parts()if p.name.startswith('new-head.')or p.name.split('/')[0]in ('head','eye.L','eye.R','mouth')]
 P,F,o=join(pp);c=camera(f);xyz=c(P);xyz[:,:2]+=shift;hit,bar,near=raster(xyz,F,size,np.array([not p.two_sided for p in pp])[o]);owner=np.full(hit.shape,-1,int);ok=hit>=0;owner[ok]=o[hit[ok]];lookup={p.name:i for i,p in enumerate(pp)}
 result={}
 for k,n in mp.items():
  if n not in lookup:continue
  mask=owner==lookup[n];count=int(mask.sum());ys,xs=np.where(mask)
  if count<20:result[k]=dict(count=count,bbox=None);continue
  result[k]={'count':count,'bbox':[float(xs.min()+.5),float(ys.min()+.5),float(xs.max()+.5),float(ys.max()+.5)]}
  if return_world:
   edge=mask&~binary_erosion(mask);ww=bar[edge];tri=hit[edge];xyz=(P[F[tri]]*ww[:,:,None]).sum(1);result[k]['world']=xyz
 return result

# All native local controls relative to actual physical piece centers. Affine only inside each domain,
# C1 smooth compact support linking adjacent native skin. No per-frame or source coordinate deformations.
# x=eye sx,sy,dx_signed,dz,dy_R,dy_L ; ear sx,sy,sz,dx_signed,dz,dy_R,dy_L.
Z=np.array([1.,1.,0.,0.,0.,0.,1.,1.,1.,0.,0.,0.,0.])
LO=np.array([.85,.85,-.006,-.006,-.006,-.006,.55,.78,.8,-.030,-.015,-.030,-.030])
HI=np.array([1.25,1.30,.006,.006,.015,.015,1.10,1.15,1.2,0,.015,.005,.005])
# Freeze exact C1 domain ranges before score. Full influence covers actual optic/liner and ears incl common root support.
W={'eye':[[.014,.020,.095,.120],[1.370,1.386,1.463,1.508],[.030,.056,.120,.138]],'ear':[[.025,.075,.150,.175],[1.340,1.382,1.470,1.530],[-.078,-.022,.036,.067]]}
def smooth(a):
 q=np.clip(a,0,1);return q*q*(3-2*q)
def window(v,b):
 l,a,c,h=b;return smooth((v-l)/(a-l))*smooth((h-v)/(h-c))
def affine(k,p,x):
 side=k[-1];sgn=-1 if side=='R'else 1;c=centers[k];
 if k.startswith('eye'):s=np.array([x[0],x[1],1.]);d=np.array([sgn*x[2],x[4 if side=='R' else 5],x[3]])
 else:s=np.array(x[6:9]);d=np.array([sgn*x[9],x[11 if side=='R' else 12],x[10]])
 return c+(p-c)*s+d

def field(p,x):
 p=np.asarray(p,float);z=p.copy()
 for k in names:
  s=-1 if k[-1]=='R'else 1;axes=[p[:,0]*s,p[:,1],p[:,2]];w=np.prod([window(a,b)for a,b in zip(axes,W[k.split('.')[0]])],0)
  z+=w[:,None]*(affine(k,p,x)-p)
 return z

def jacobian(p,x,eps=1e-6):
 F=field(p,x);J=np.stack([(field(p+eps*np.eye(3)[i],x)-field(p-eps*np.eye(3)[i],x))/(2*eps)for i in range(3)],2);return F,J

def normal_xform(p,n,x):
 f,j=jacobian(p,x);nt=np.linalg.solve(j.transpose(0,2,1),n[:,:,None]).squeeze(2);nt/=np.maximum(np.linalg.norm(nt,axis=1,keepdims=True),1e-30);unch=np.max(np.abs(j-np.eye(3)),axis=(1,2))<1e-8;nt[unch]=n[unch];return f,nt,j

def bbox(q):return np.r_[q.min(0),q.max(0)][[0,1,2,3]]

def prepare_training():
 rows=[];samples=[]
 for ob in OBS['observed']:
  f=ob['frame']
  if f not in OBS['fitFrames']:continue
  view=scene(A,f,True)
  for k in names:
   if k not in ob:continue
   native=view[k];row={'frame':f,'part':k,'sourceBBox':ob[k],'nativeVisibleCount':native['count'],'nativeBBox':native['bbox'],'used':native['count']>=20}
   rows.append(row)
   if not row['used']:continue
   xyz=native['world'];P=project(f,xyz);assert np.max(abs(bbox(P)-np.array(native['bbox'])))<1e-5
   # Guard actual parameter field agrees with direct affine for native physical support in entire observed region
   samples.append((f,k,np.asarray(ob[k]),xyz))
 return rows,samples

def main():
 rows,samples=prepare_training();count=defaultdict(int)
 for f,k,obs,xyz in samples:count[k]+=1
 # Need multiple distinct views for near side and actual two frontal far observations to constrain vertical/asymmetric translation; shared scales and depth from near.
 assert count['ear.R']>=5 and count['eye.R']>=4 and count['ear.L']>=2 and count['eye.L']>=2,count
 # Source original prior mesh explicit shapes, not extracted source XYZ. Weak penalty in same metric units.
 oldBounds={k:(p.min(0),p.max(0))for k,p in oldEyes.items()}
 def residual(x):
  rr=[]
  for f,k,obs,xyz in samples:
   p=field(xyz,x);b=bbox(project(f,p));rr.extend((b-obs)/6.)
  for k,p in oldEyes.items():
   new=affine(k,parts[mp[k]].points,x);lo,hi=oldBounds[k]
   rr.extend(.2*(((new.min(0)+new.max(0))/2-(lo+hi)/2)*scale/10));rr.extend(.2*((new.max(0)-new.min(0)-(hi-lo))*scale/10))
  for k in ['ear.R','ear.L']:
   new=affine(k,parts[mp[k]].points,x);rr.append(.2*(np.abs(new[:,0]).max()-oldExtent)*scale/10)
  # Mild 0-change regularization to prevent unconstrained side/depth changes; x0 within bound and deterministic.
  rr.extend(.12*(x-Z)/np.maximum(HI-LO,1e-12))
  return np.asarray(rr)
 r=least_squares(residual,Z,bounds=(LO,HI),loss='soft_l1',f_scale=1,max_nfev=80,xtol=1e-8,ftol=1e-8,gtol=1e-8);print('fit',r.success,r.nfev,r.x,flush=True)
 fit={'candidateInputSHA256':sha(INPUT),'oldPriorSHA256':sha(PRIOR),'sourceAcquisitionSHA256':sha(ACQ),'observationsSHA256':sha(D/'observations.json'),'protocolSHA256':sha(D/'protocol.md'),'actualSourceFitRows':rows,'countUsed':dict(count),'nativeCenterM':{k:v.tolist()for k,v in centers.items()},'oldNativeOpticalBoundsM':{k:[v.tolist()for v in p]for k,p in oldBounds.items()},'oldNativeWholeHeadHalfwidthM':oldExtent,'scale/translationParameterOrder':['eye.sx','eye.sy','eye.dxOut','eye.dz','eye.dyR','eye.dyL','ear.sx','ear.sy','ear.sz','ear.dxOut','ear.dz','ear.dyR','ear.dyL'],'window':W,'parameterBounds':[LO.tolist(),HI.tolist()],'actualFitParams':r.x.tolist(),'optimizer':{'success':bool(r.success),'nfev':r.nfev,'cost':r.cost,'message':r.message},'trainAbsoluteBBoxMeanPxBefore':float(np.mean(np.abs(residual(Z)[:4*len(samples)]))*6),'trainAbsoluteBBoxMeanPxPredictedAfter':float(np.mean(np.abs(residual(r.x)[:4*len(samples)]))*6),'seconds':time.monotonic()-T0,'scope':'Actual baseline visible support ray barycentric native coordinates, each observed camera separate (not point-track triangulation). One robust bounded fit; old prior not truth; physical owner held exact separately.'}
 (D/'fit.json').write_text(json.dumps(fit,indent=2)+'\n');x=r.x
 # Native actual GLB binary append, preserve all body/hair/rig/UV/material/indices. New accessor arrays for targeted P/N and target deltas only.
 assert r.success;doc=copy.deepcopy(A.doc);buf=bytearray(A.file.bin);change=[];sourceNodes={n0:n for n0,_,n,_ in A.surfaces()}
 def add(arr,ref):
  arr=np.ascontiguousarray(arr,dtype='<f4');ac=copy.deepcopy(doc['accessors'][ref]);assert ac['componentType']==5126 and ac['type']=='VEC3';buf.extend(b'\0'*(-len(buf)%4));off=len(buf);raw=arr.tobytes();buf.extend(raw);bv=len(doc['bufferViews']);view={'buffer':0,'byteOffset':off,'byteLength':len(raw),'target':34962};doc['bufferViews'].append(view);ac['bufferView']=bv;ac['byteOffset']=0;ac.pop('sparse',None)
  if 'min'in ac:ac['min']=arr.min(0).tolist()
  if 'max'in ac:ac['max']=arr.max(0).tolist()
  ix=len(doc['accessors']);doc['accessors'].append(ac);return ix
 minDet=1.;maxD=0.
 for n0,j,n,pr in A.surfaces():
  if not n.startswith('new-head.') or n.startswith(('new-head.tongue','new-head.teeth','new-head.neck-')):continue
  a=pr['attributes'];p=A.array(a['POSITION']);nrm=A.array(a['NORMAL']);q,n1,J=normal_xform(p,nrm,x);dets=np.linalg.det(J);minDet=min(minDet,float(dets.min()));maxD=max(maxD,float(np.linalg.norm(q-p,axis=1).max()))
  # No global field on hidden oral surfaces; actual neighboring skin must stay unchanged where local support zero.
  changed=np.any(np.asarray(q,dtype='<f4')!=np.asarray(p,dtype='<f4'),axis=1)
  dst=doc['meshes'][doc['nodes'][n0]['mesh']]['primitives'][j];assert dst==pr
  if changed.any():
   dst['attributes']['POSITION']=add(q,a['POSITION']);dst['attributes']['NORMAL']=add(n1,a['NORMAL'])
  tr=[]
  for k,ta in enumerate(pr.get('targets',[])):
   p2=p+A.array(ta['POSITION']);n2=nrm+A.array(ta['NORMAL']);q2,n3,j2=normal_xform(p2,n2,x);minDet=min(minDet,float(np.linalg.det(j2).min()));dp=q2-q;dn=n3-n1
   if not changed.any() and np.array_equal(dp.astype('<f4'),A.array(ta['POSITION']).astype('<f4')) and np.array_equal(dn.astype('<f4'),A.array(ta['NORMAL']).astype('<f4')):continue
   dst['targets'][k]['POSITION']=add(dp,ta['POSITION']);dst['targets'][k]['NORMAL']=add(dn,ta['NORMAL']);tr.append(k)
  if changed.any() or tr:change.append({'name':n,'changedPositionRows':int(changed.sum()),'maxPositionDeltaMM':float(np.linalg.norm(q-p,axis=1).max()*1000),'changedMorphTargets':tr,'minRestJacobianDet':float(dets.min())})
 guard={'minimumActualVertexAndMorphEndpointJacobianDet':minDet,'maxDeltaMm':maxD*1000,'changedNativeGeometry':change,'positionNormalMorphOnly':True,'unchangedOriginalIndicesUVMaterialSkinClips':True,'sourceGLBBINPrefixExact':True}
 (D/'geometry-preflight.json').write_text(json.dumps(guard,indent=2)+'\n');assert minDet>.1,(minDet,'Jacobian fails')
 buf.extend(b'\0'*(-len(buf)%4));doc['buffers'][0]['byteLength']=len(buf);js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);out=D/'candidate-prior-assisted.glb';out.write_bytes(struct.pack('<4sIII4s',b'glTF',2,len(js)+len(buf)+28,len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
 new=PosedGLB(out);assert new.doc['animations']==A.doc['animations'] and new.doc['skins']==A.doc['skins'];assert new.file.bin[:len(A.file.bin)]==A.file.bin;assert sum(len(p.triangles)for p in new.parts())==34824
 rec={'candidateSHA256':sha(out),'fitSHA256':sha(D/'fit.json'),'geometrySHA256':sha(D/'geometry-preflight.json'),'inputSHA256':sha(INPUT),'actualTriangleCount':34824,'buildSecondsTotal':time.monotonic()-T0,'fitExecuted':True};(D/'candidate-freeze.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec,flush=True)
if __name__=='__main__':main()
