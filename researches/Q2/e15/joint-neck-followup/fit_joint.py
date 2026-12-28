"""One six-control C2 joint fit: source-visible support + actual facet fairness."""
from geometry import *
from scipy.optimize import least_squares
import argparse,time
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--baseline-b',type=Path,required=True);a=p.parse_args();S0=a.source;B0=a.baseline_b
assert not (D/'candidate.glb').exists()
assert sha(S0/'marker-head-joined.glb')==CFG['source_glb_sha256']
assert sha(B0/'candidate.glb')==CFG['B_candidate_sha256'] and sha(B0/'candidate-freeze.json')==CFG['B_frozen_train_receipt_sha256']
assert sha(D/'pinned-fit/head_neck.py')==CFG['e17_head_neck_sha256'] and sha(D/'pinned-fit/outline_surface.py')==CFG['e17_outline_surface_sha256']
tr=json.loads((D/'train-receipt.json').read_text());assert sha(D/'train-only.npz')==tr['train_only_sha256']
z=np.load(D/'train-only.npz');assert z['frame'].tolist()==CFG['train']and not set(z['frame'])&set(CFG['held'])
t0=time.monotonic();R=read_glb(S0/'marker-head-joined.glb');g=Geometry(R);cs=CFG['fixed_cameras'];O=CFG['optimization'];obs=[];slices={};pp=[];kk=[];cnt=[];counts={}
for frame,m,yaw,slide in zip(z['frame'],z['masks'],z['yaws'],z['slides']):
 ox,vec=camera_raw(yaw)
 oo=observations(m,float(yaw),-float(slide));counts[int(frame)]={k:sum(x[0]==k for x in oo)for k in ('neck','jaw')}
 for grp,side,y,v in oo:
  if y not in slices:slices[y]=g.section(y)
  x,k=slices[y]
  # Negate left edge so all observations are a maximum support function.
  sign=1 if side==1 else -1
  pp.append(sign*(ox+x@vec));kk.append(sign*np.einsum('vdk,d->vk',k,vec));cnt.append(len(x))
  obs.append({'group':grp,'frame':int(frame),'side':side,'y':y,'target':v,'sign':sign})
N=len(obs);groups={k:np.array([i for i,r in enumerate(obs)if r['group']==k])for k in ('jaw','neck')};assert len(groups['neck'])==318 and len(groups['jaw'])>40
nmax=max(cnt);P=np.full((N,nmax),-1e9,np.float64);K=np.zeros((N,nmax,6),np.float64)
for i,(x,k) in enumerate(zip(pp,kk)):P[i,:len(x)]=x;K[i,:len(x)]=k
T=np.array([r['target']*r['sign']for r in obs]);W=np.ones(N)
for i in groups.values():W[i]=np.sqrt(N/(2*len(i)))
priorY=np.array(CFG['neck_section_yH'])*H
s0,s1=[g.section(y)for y in priorY]
def width(s,q):
 p,k=s;x=p[:,0]+k[:,0]@q;return float(x.max()-x.min())
wA=[width(s,np.zeros(6))for s in [s0,s1]]
face_scale=O['fairness_px_per_unit_normal_difference']*np.sqrt(N/int(g.joint.sum()))
penalty_scale=O['mechanical_prior_weight_per_px']*np.sqrt(N)
def parts(q):
 dat=(np.max(P+np.einsum('ijk,k->ij',K,q),axis=1)-T)*W
 fairness=g.fair(q).ravel()*face_scale
 wa,wb=width(s0,q),width(s1,q)
 prior=np.array([max(0,wb-O['target_flare_prior_ratio']*wa),max(0,wb-O['target_lower_prior_ratio']*wA[1])])*penalty_scale
 reg=q*O['amplitude_regularization_px_per_10px']/10*np.sqrt(N/6)
 return dat,fairness,prior,reg
def fn(q):return np.concatenate(parts(q))
def summary(q):
 pred=np.max(P+np.einsum('ijk,k->ij',K,q),axis=1)
 return {'train_group_MAE_px':{k:float(np.mean(np.abs(pred[i]-T[i])))for k,i in groups.items()},'widths_px':[width(s0,q),width(s1,q)],'raw_residual_norms':dict(zip(('data','fair','prior','reg'),[float(np.linalg.norm(x))for x in parts(q)]))}
# Save exact admissible training observation roster before optimizer.
ob={'source_train_receipt_sha256':sha(D/'train-receipt.json'),'rows':obs,'counts_by_frame':counts,'group_counts':{k:len(i)for k,i in groups.items()},'scope':'Source visible outer edges. No held arrays read. A and B immutable, C training only.'}
(D/'train-support.json').write_text(json.dumps(ob,indent=2)+'\n')
print('train support',ob['group_counts'],'initial',summary(np.zeros(6)),flush=True)
bound=CFG['knob_bound_px']
fit=least_squares(fn,np.zeros(6),bounds=(-bound,bound),loss=O['data_loss'],f_scale=O['f_scale_px'],max_nfev=O['max_nfev'],ftol=O['ftol'],xtol=O['xtol'],gtol=O['gtol'])
q=fit.x;assert np.isfinite(q).all()
P1,N1,protect,support=g.actual(q,R)
assert np.array_equal(P1[protect],R['P'][protect])and np.array_equal(P1[:,1],R['P'][:,1])and np.array_equal(N1[~support],R['N'][~support])
assert np.array_equal(P1.reshape(73,73,3)[:49],R['P'].reshape(73,73,3)[:49])
assert np.array_equal(P1.min(0),R['P'].min(0))and np.array_equal(P1.max(0),R['P'].max(0))
B=bytearray(R['bytes']);B[R['po']:R['po']+P1.nbytes]=P1.tobytes();B[R['no']:R['no']+N1.nbytes]=N1.tobytes()
(D/'candidate.glb').write_bytes(B);A=read_glb(D/'candidate.glb')
assert np.array_equal(A['P'],P1)and np.array_equal(A['N'],N1)and np.array_equal(A['F'],R['F'])and np.array_equal(A['UV'],R['UV'])and A['json_raw']==R['json_raw']
r={'A_sha256':CFG['source_glb_sha256'],'B_sha256':CFG['B_candidate_sha256'],'train_receipt_sha256':sha(D/'train-receipt.json'),'train_support_sha256':sha(D/'train-support.json'),'prereg_source_sha256':sha(D/'prereg-source.sha256'),'protected_held_not_read':CFG['held'],'q_px':q.tolist(),'actual_active_dof':len(q),'solver':{'status':int(fit.status),'nfev':fit.nfev,'njev':fit.njev,'cost':fit.cost,'optimality':fit.optimality,'message':fit.message},'initial':summary(np.zeros(6)),'final':summary(q),'position_sha256':arr_hash(P1),'normal_sha256':arr_hash(N1),'source_indices_sha256':arr_hash(R['F']),'source_uv_sha256':arr_hash(R['UV']),'protected_position_count':int(protect.sum()),'protected_normal_count':int((~support).sum()),'actual_changed_position_count':int(np.any(P1!=R['P'],axis=1).sum()),'actual_changed_normal_count':int(np.any(N1!=R['N'],axis=1).sum()),'max_position_delta_px':float(np.linalg.norm(P1.astype(float)-R['P'].astype(float),axis=1).max()*H),'candidate_sha256':sha(D/'candidate.glb'),'seconds':time.monotonic()-t0}
(D/'candidate-freeze.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
print(json.dumps(r,indent=2),flush=True)
