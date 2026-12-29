"""One fixed rear-edge shape fit, append-only standard GLB variant.
No held scoring or candidate tuning."""
from pathlib import Path
import sys,json,struct,copy,time
import numpy as np
from scipy.optimize import lsq_linear
from common import *
repo,wd,src=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
from render_views import Camera
T=time.monotonic();assert sha(src)==SOURCE_SHA and not (wd/'candidate.glb').exists()
for a,b in (x.split('  ',1)for x in (wd/'prereg.sha256').read_text().splitlines()):assert sha(wd/b)==a,b
obs=json.loads((wd/'observation.json').read_text());assert sha(repo/obs['source_path'])==obs['source_sha256']
M=PosedGLB(src);S=native_surfaces(M);rest={p.name:p for p in M.parts()}
cam,ppm=camera(obs,3,obs['rear_fit_rect'],Camera);rect=obs['rear_fit_rect']
target=np.array(obs['rear_visible_inner_rail_rows'],float);ys=target[:,0]
A=[];B=[];rail_rows=[]
for name in COAT:
 _,_,p=S[name];at=arrays(M,p);P=at['POSITION'];_,UV=coat_chart(P,at['TEXCOORD_0'])
 old,q=rail_projection(rest[name].points,cam,rect,ys)
 sign=1. if name==COAT[0]else -1. # rear camera right is world -X
 design=np.stack([np.interp(ys,q[:,1],basis(UV[:,-1,1])[:,k])for k in range(3)],1)*sign*ppm
 # Right skin/rail belongs world negative-X R panel, left belongs world positive-X L panel.
 want=target[:,2 if name==COAT[0]else 1]
 A.append(design);B.append(want-old)
 rail_rows.append({'name':name,'source_target_x':want.tolist(),'old_native_x':old.tolist(),'sample_t':np.interp(ys,q[:,1],UV[:,-1,1]).tolist()})
A,B=np.vstack(A),np.concatenate(B)
sol=lsq_linear(A,B,bounds=(-.035,.075),method='bvls',tol=1e-12)
assert sol.success and np.linalg.matrix_rank(A)==3
controls=sol.x
print('THREE shared fixed source controls mm',controls*1000,flush=True)
doc=copy.deepcopy(M.doc);blob=bytearray(M.file.bin)
assert len(doc['buffers'])==1 and len(blob)%4==0
def put(k,data,old):
 data=np.ascontiguousarray(data,'<f4');off=len(blob);q=data.tobytes();blob.extend(q)
 v=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(q),target=34962))
 c=copy.deepcopy(doc['accessors'][old]);c['bufferView']=v;c.pop('byteOffset',None)
 if k=='POSITION':c.update(min=data.min(0).tolist(),max=data.max(0).tolist())
 else:
  if 'min'in c:c['min']=data.min(0).tolist()
  if 'max'in c:c['max']=data.max(0).tolist()
 i=len(doc['accessors']);doc['accessors'].append(c);return i
def gnorm(P,F):
 q=P[F];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);out=np.zeros_like(P,dtype=float)
 for i in range(3):np.add.at(out,F[:,i],n)
 l=np.linalg.norm(out,axis=1);assert np.all(l>1e-14)
 return out/l[:,None],n
def turn_normals(P,Q,N,F):
 g0,f0=gnorm(P,F);g1,f1=gnorm(Q,F);c=np.clip(np.einsum('ij,ij->i',g0,g1),-1,1)
 moved=np.any(P!=Q,axis=1);faces=np.any(moved[F],axis=1);affected=np.unique(F[faces]);k=affected
 assert np.all(c[k]>-.98)
 cross=np.cross(g0[k],g1[k]);n=N.copy()
 u=N[k].astype(float);v=u+np.cross(cross,u)+np.cross(cross,np.cross(cross,u))/(1+c[k,None])
 n[k]=(v/np.linalg.norm(v,axis=1)[:,None]).astype(N.dtype)
 assert np.array_equal(n[np.setdiff1d(np.arange(len(P)),k)],N[np.setdiff1d(np.arange(len(P)),k)])
 dot=(f0*f1).sum(1)/np.maximum(np.linalg.norm(f0,axis=1)*np.linalg.norm(f1,axis=1),1e-30)
 return n,moved,affected,float(dot.min())
records=[]
for side,coat,hem in [('R',COAT[0],HEM[0]),('L',COAT[1],HEM[1])]:
 _,_,p=S[coat];at=arrays(M,p);chart,UV=coat_chart(at['POSITION'],at['TEXCOORD_0']);y0,y1=chart[0,-1,1],chart[-1,-1,1]
 sign=-1 if side=='R'else 1
 for name in (coat,hem):
  node,pi,p=S[name];at=arrays(M,p);P=at['POSITION'].astype(float);F=M.triangles(name,p)
  if name==coat:
   uv=at['TEXCOORD_0'];delta=(basis(uv[:,1])@controls)*smooth((uv[:,0]-.55)/.45)*sign
   zero=(uv[:,1]<=.24)|(uv[:,0]<=.55);assert not np.any(delta[zero])
  else:
   assert P.shape==(98,3) and len(F)==192
   center=P[:96].reshape(16,6,3).mean(1);tt=np.clip((center[:,1]-y0)/(y1-y0),0,1)
   assert np.all(np.diff(tt)>0)
   d=(basis(tt)@controls)*sign;delta=np.r_[np.repeat(d,6),d[0],d[-1]]
   zero=np.r_[np.repeat(tt<=.24,6),tt[0]<=.24,tt[-1]<=.24]
  Q=P.copy();Q[:,0]+=delta;Q=Q.astype('<f4');P=P.astype('<f4')
  assert np.array_equal(P[zero],Q[zero])
  N,moved,affected,mindot=turn_normals(P.astype(float),Q.astype(float),at['NORMAL'],F)
  if name==coat:
   thickness=float(np.max(np.abs((Q[408:]-Q[:408])-(P[408:]-P[:408]))))
   assert thickness<1e-7
  else:thickness=None
  new=doc['meshes'][doc['nodes'][node]['mesh']]['primitives'][pi]
  for k,v in [('POSITION',Q),('NORMAL',N)]:new['attributes'][k]=put(k,v,p['attributes'][k])
  records.append({'name':name,'V':len(P),'T':len(F),'changedP':int(moved.sum()),'changedNormalNeighborhood':int(len(affected)),
    'maxDisplacementMm':float(np.abs(Q[:,0]-P[:,0]).max()*1000),'minOldNewFacetDot':mindot,
    'exactProtectedPositionCount':int(zero.sum()),'pairedThicknessVectorFloat32MaxDeltaM':thickness})
doc['buffers'][0]['byteLength']=len(blob)
j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4)
data=struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(blob),len(j),b'JSON')+j+struct.pack('<I4s',len(blob),b'BIN\0')+blob
path=wd/'candidate.glb';path.write_bytes(data)
result={'sourceSHA':sha(src),'candidateSHA':sha(path),'controls_m':controls.tolist(),'active_bounds':sol.active_mask.tolist(),
 'ray_target_scope':'Rear source manual rail x only, fixed three shared lateral controls. No source skin interval or held support supplied to fit.',
 'rail_rows':rail_rows,'parts':records,'source_rows':target.tolist(),'actual_train_linear_residual_px':float(np.mean(abs(A@controls-B))),
 'fit_export_elapsed_s':time.monotonic()-T}
(wd/'build.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
print('candidate',sha(path),'elapsed',result['fit_export_elapsed_s'],flush=True)
