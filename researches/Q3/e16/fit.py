"""Fit from actual training-only visible label and optional camera depth packets."""
from pathlib import Path
import sys,json,hashlib,collections,ast,time,os
import numpy as np
H=Path(__file__).resolve().parent;E15=Path(os.environ['ANIMAKE_E15_REPORT']).resolve(strict=True);E11=Path(os.environ['ANIMAKE_E11_REPLAY']).resolve(strict=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def frozen_func(path,name):
 tree=ast.parse(path.read_text());node=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==name);ns={'np':np,'collections':collections};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns);return ns[name]
sections=frozen_func(E15/'fit.py','sections');farthest=frozen_func(E11/'fit.py','farthest')

def project(P,c,N):
 q=(P-np.array(c['target_m']))@np.asarray(c['axes_right_up_back']).T;s=N/c['picture_height_m'];return np.c_[N/2+s*q[:,0],N/2-s*q[:,1],q[:,2]]
def visible_hull(mask,labels,cfg):
 N=128;g=(np.arange(N)+.5)/N-.5;P=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3)*cfg['span_m']+np.asarray(cfg['target_m']);flat=np.arange(len(P));K=cfg['K'];views=cfg['train_views']
 for m,c in zip(mask,views):
  q=project(P,c,N);x=np.floor(q[:,0]).astype(np.int32);y=np.floor(q[:,1]).astype(np.int32);v=(x>=0)&(x<N)&(y>=0)&(y<N);keep=np.zeros(len(P),bool);keep[v]=m[y[v],x[v]];P=P[keep];flat=flat[keep]
 assert len(P)>0;vi=[];vl=[];cov=[]
 for m,l,c in zip(mask,labels,views):
  q=project(P,c,N);x=np.floor(q[:,0]).astype(np.int32);y=np.floor(q[:,1]).astype(np.int32);pix=y*N+x;order=np.lexsort((flat,-q[:,2],pix));best=order[np.r_[True,np.diff(pix[order])!=0]];v=l[y[best],x[best]];assert np.all((v>=1)&(v<=K+1));vi.append(best);vl.append(v);cov.append({'actual_mask_pixels':int(m.sum()),'frontmost_proxy_pixels':len(best),'coverage':float(len(best)/m.sum())})
 sel,inv=np.unique(np.concatenate(vi),return_inverse=True);votes=np.zeros((len(sel),K+2),np.int32);np.add.at(votes,(inv,np.concatenate(vl)),1);L=np.argmax(votes,axis=1);return P[sel],L,{'occupied_voxels':len(P),'unique_frontmost_proxy_points':len(sel),'conflicting_id_votes':int(np.sum((votes>0).sum(1)>1)),'modal_label_counts':np.bincount(L,minlength=K+2).tolist(),'per_view':cov}
def depth_points(B,cfg):
 N=128;K=cfg['K'];pts=[];labs=[];counts=[]
 for lab,dep,c in zip(B['labels'],B['depth_camera_m'],cfg['train_views']):
  valid=(lab>=1)&(lab<=K);assert np.array_equal(valid,np.isfinite(dep));y,x=np.nonzero(valid);s=N/c['picture_height_m'];q=np.c_[((x+.5)-N/2)/s,(N/2-(y+.5))/s,dep[valid]];xyz=np.array(c['target_m'])+q@np.asarray(c['axes_right_up_back']);pts.append(xyz);labs.append(lab[valid]);counts.append(len(xyz))
 P=np.vstack(pts);L=np.concatenate(labs);raw=len(P);keys=np.c_[np.rint(P*1e7).astype(np.int64),L];_,idx=np.unique(keys,axis=0,return_index=True);idx.sort();return P[idx],L[idx],{'observed_visible_target_pixels':raw,'dedup_points':len(idx),'per_view_pixel_counts':counts,'target_label_counts':np.bincount(L[idx],minlength=K+2).tolist()}

def shared_frame(A):
 center=A.mean(0);Q=A-center;_,vec=np.linalg.eigh(Q.T@Q);w=vec[:,-1];iflip=np.argmax(np.abs(w));w=w if w[iflip]>=0 else -w;ref=np.eye(3)[np.argmin(np.abs(w))];u=np.cross(ref,w);u/=np.linalg.norm(u);v=np.cross(w,u);axes=np.stack([u,v,w]);assert np.allclose(axes@axes.T,np.eye(3),atol=1e-12) and np.linalg.det(axes)>0;return center,axes

def run():
 train=H/'train';cfg=json.loads((train/'camera.json').read_text());K=cfg['K'];assert sha(train/'A-mask-ids.npz')==cfg['A_mask_ids_sha256'];assert sha(train/'B-visible-depth.npz')==cfg['B_observed_depth_sha256'];aa=np.load(train/'A-mask-ids.npz',allow_pickle=False);assert set(aa.files)=={'mask','labels'};st=time.perf_counter();PA,LA,ra=visible_hull(aa['mask'],aa['labels'],cfg);ta=time.perf_counter()-st
 bb=np.load(train/'B-visible-depth.npz',allow_pickle=False);assert set(bb.files)=={'mask','labels','depth_camera_m'} and np.array_equal(bb['mask'],aa['mask'])and np.array_equal(bb['labels'],aa['labels']);st=time.perf_counter();PB,LB,rb=depth_points(bb,cfg);tb=time.perf_counter()-st
 O=H/'fit';assert not O.exists();O.mkdir(mode=0o700);np.savez_compressed(O/'A-proxy-support.npz',points=PA,labels=LA);np.savez_compressed(O/'B-depth-support.npz',points=PB,labels=LB);out={'A':[],'B':[]};ids={'A':[],'B':[]};rows=[];st=time.perf_counter();Kfit=0
 for i,g in enumerate(cfg['selected_original_source_ids'],1):
  A=PA[LA==i];B=PB[LB==i];count=min(len(A),len(B),120);rec={'id':i,'native_source_mass':g,'A_support':len(A),'B_support':len(B),'same_max_samples':count,'admitted':False}
  if count<18:rec['failure']='less than 18 matched support points';rows.append(rec);continue
  SA=A[farthest(A,count)];SB=B[farthest(B,count)];center,axes=shared_frame(SA);rec.update(shared_frame_origin_A=center.tolist(),shared_frame_axes_A=axes.tolist(),A_sample_sha256=hashlib.sha256(SA.tobytes()).hexdigest(),B_sample_sha256=hashlib.sha256(SB.tobytes()).hexdigest(),row_count=17,triangle_cap=64);cands={}
  # Both must be admissible, preserve target roster on failure; no fallback or rerun.
  for name,S in [('A',SA),('B',SB)]:
   try:
    T,V,F,sect=sections((S-center)@axes.T,17);Tw=T@axes+center;Vw=V@axes+center;assert len(Tw)==64 and np.isfinite(Tw).all();cands[name]=(Tw,Vw,F,sect)
   except (ValueError,AssertionError,np.linalg.LinAlgError)as ex:rec['failure']=name+' fixed-section degeneracy: '+type(ex).__name__;break
  if len(cands)!=2:rows.append(rec);continue
  for name,(T,V,F,sect)in cands.items():out[name].append(T);ids[name].extend([i]*len(T));np.savez_compressed(O/f'{name}-rails-{i}.npz',vertices=V,faces=F);rec[name+'_section_receipt']=sect
  rec['admitted']=True;Kfit+=1;rows.append(rec)
 for name in ('A','B'):
  T=np.concatenate(out[name])if out[name]else np.empty((0,3,3));I=np.array(ids[name],np.uint8);assert len(T)==len(I)==64*Kfit<=64*K;np.save(O/f'{name}-triangles.npy',T,allow_pickle=False);np.save(O/f'{name}-ids.npy',I,allow_pickle=False)
 receipt={'schema':'Q3-e16-observation-factor-fit-v1','camera_sha256':sha(train/'camera.json'),'A_input_sha256':cfg['A_mask_ids_sha256'],'B_input_sha256':cfg['B_observed_depth_sha256'],'exact_same_train_labels_and_masks':True,'exact_e15_sheet_operator_sha256':sha(E15/'fit.py'),'exact_e11_sample_operator_sha256':sha(E11/'fit.py'),'A_support':ra,'B_support':rb,'targets':rows,'K':K,'K_fit_both':Kfit,'A_triangles':64*Kfit,'B_triangles':64*Kfit,'A_mesh_sha256':sha(O/'A-triangles.npy'),'B_mesh_sha256':sha(O/'B-triangles.npy'),'A_group_ids_sha256':sha(O/'A-ids.npy'),'B_group_ids_sha256':sha(O/'B-ids.npy'),'A_proxy_wall_s':ta,'B_backproject_wall_s':tb,'matched_both_sheet_wall_s':time.perf_counter()-st,'fit_source_policy':'No private truth or held native geometry; A derived silhouette proxy, B native visible target depth at each known camera and pixel. Shared target local PCA frames from A only.'};(O/'fit-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n');print('targets',[(x['native_source_mass'],x['A_support'],x['B_support'],x['same_max_samples'],x['admitted'])for x in rows],'matched targets',Kfit,'triangles each',64*Kfit,'receipt',sha(O/'fit-receipt.json'))
if __name__=='__main__':run()
