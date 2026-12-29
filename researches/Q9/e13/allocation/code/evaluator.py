"""New comparative evaluator, exact old pipeline for core metric; no fitting."""
import sys,json,hashlib,time,importlib.util,collections,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
D=Path(__file__).resolve().parent;R=Path(sys.argv[1]);O=Path(sys.argv[2])
spec=importlib.util.spec_from_file_location('old_eval',O/'evaluate-validation.py');old=importlib.util.module_from_spec(spec);sys.path.insert(0,str(O));spec.loader.exec_module(old)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
region=[('hands',('Hand','Proximal','Intermediate','Distal')),('feet',('Foot','Toe')),('legs',('UpperLeg','LowerLeg')),('arms',('UpperArm','LowerArm','Shoulder')),('neck',('Neck','Head')),('torso',('Hips','Spine','Chest','Breast'))]
def reg(m):
 w=m['W'][m['ids']];names=m['joints'];a=np.stack([w[:,[i for i,j in enumerate(names)if any(t in j for t in tags)]].sum(1)for _,tags in region],1);return a[m['F']].mean(1).argmax(1)
def sample_n(P,F,rng,n=180):
 t=P[F];c=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);ar=np.linalg.norm(c,axis=1);N=c/np.maximum(ar[:,None],1e-30);ii=rng.choice(len(t),n,p=ar/ar.sum());u=np.sqrt(rng.random(n));v=rng.random(n);w=np.c_[1-u,u*(1-v),u*v];return np.einsum('ni,nij->nj',w,t[ii]),N[ii]
def distance_vec(q,T):
 a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;w=q-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);we=np.einsum('ij,ij->i',w,e);wf=np.einsum('ij,ij->i',w,f);den=ee*ff-ef*ef;valid=den>1e-28
 u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(den),where=valid);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(den),where=valid);inside=valid&(u>=0)&(v>=0)&(1-u-v>=0);r=w-u[:,None]*e-v[:,None]*f;d=np.where(inside,np.einsum('ij,ij->i',r,r),np.inf)
 for x,y in [(a,b),(b,c),(c,a)]:
  h=y-x;z=q-x;norm=np.einsum('ij,ij->i',h,h);g=np.divide(np.einsum('ij,ij->i',z,h),norm,out=np.zeros_like(norm),where=norm>1e-28);z-=np.clip(g,0,1)[:,None]*h;d=np.minimum(d,np.einsum('ij,ij->i',z,z))
 return d
def near_n(q,qn,P,F):
 t=P[F];c=t.mean(1);rad=float(np.linalg.norm(t-c[:,None,:],axis=2).max());tree=cKDTree(c);ij=tree.query(q,k=min(16,len(c)))[1];out=[];ang=[];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
 for x,nn,ix in zip(q,qn,ij):
  ix=np.atleast_1d(ix);d=math.sqrt(distance_vec(x,t[ix]).min());ids=np.array(tree.query_ball_point(x,d+rad+1e-12));dd=distance_vec(x,t[ids]);j=dd.argmin();out.append(math.sqrt(dd[j]));ang.append(float(np.degrees(np.arccos(np.clip(n[ids[j]]@nn,-1,1)))))
 return np.array(out)*1000,np.array(ang)
def region_measure(a,b,s,seed):
 A,B=a['P'][s],b['P'][s];out={}
 for i,(n,_)in enumerate(region):
  f=a['F'][a['region']==i];g=b['F'][b['region']==i];rng=np.random.default_rng(seed+i);p,pn=sample_n(A,f,rng);q,qn=sample_n(B,g,rng);u,un=near_n(p,pn,B,g);v,vn=near_n(q,qn,A,f);d=np.r_[u,v];an=np.r_[un,vn];out[n]={'source_to_candidate_RMS_mm':float(np.sqrt((u*u).mean())),'bidirectional_RMS_mm':float(np.sqrt((d*d).mean())),'normal_mean_deg':float(an.mean()),'normal_p95_deg':float(np.quantile(an,.95)),'samples_each':180,'source_triangles':len(f),'candidate_triangles':len(g)}
 return out
def main():
 t=time.monotonic();prev=json.load(open(O/'evaluation.json'));prior_pairs=json.load(open(O/'contact-identity.json'));old.D=O;source=old.inspect('PC-original-copy');A=old.inspect('PC-12126');old.D=D;C=old.inspect('C-12126');models={'source':source,'A':A,'C':C}
 for m in models.values():m['region']=reg(m)
 old.D=D;lib=old.init();E=D/'evaluation';E.mkdir(exist_ok=False);F=E/'frames';F.mkdir();report={'scope':'Actual standard native GLB reload. Original evaluator core unchanged; historical A metrics remain exact original, rechecked source pair identities, source and C same six states/four cameras. Region metric source-face weight-dominant partition and exact nearest triangle within same partition; geometric normals only, 180 weighted area samples per direction. No held fitting.','readback':C['readback'],'exact_retained_poses':{},'states':{},'gates':{}}
 pos=np.searchsorted(source['ids'],C['ids']);assert np.array_equal(source['ids'][pos],C['ids']);srcids=source['lineage']['physical_source_face'];cids=C['lineage']['physical_source_face']
 for si,s in enumerate(old.states):
  pc=source['P'][s];p=C['P'][s];f=C['F'];r={'A_original':prev['state_metrics'][s]['PC-12126'],'C':{}}
  assert np.array_equal(pc[pos],p);report['exact_retained_poses'][s]=float(np.max(np.abs(pc[pos]-p)))
  orig_pairs=old.exact(pc,source['F'],np.ones(len(source['F']),bool));cp=old.exact(p,f,np.ones(len(f),bool));assert len(orig_pairs)==prev['state_metrics'][s]['PC-original-copy']['strict_pairs']
  ss={tuple(sorted(x))for x in srcids[orig_pairs].tolist()};cc={tuple(sorted(x))for x in cids[cp].tolist()}
  np.savez_compressed(E/(s+'-pair-ids.npz'),source=np.array(sorted(ss),int).reshape(-1,2),C=np.array(sorted(cc),int).reshape(-1,2),C_new=np.array(sorted(cc-ss),int).reshape(-1,2))
  regn=[z[0]for z in region];rc=collections.Counter('|'.join(sorted([regn[C['region'][i]],regn[C['region'][j]]]))for i,j in cp)
  r['source_pairs']=len(ss);r['C']={'topology':old.topo(p,f),'strict_pairs':len(cc),'strict_pair_regions':dict(rc),'same_source_pair_ids':len(cc&ss),'new_source_pair_ids':len(cc-ss),'lost_source_pair_ids':len(ss-cc),'previous_A_source_pair_receipt':prior_pairs['states'][s]['PC-12126'],'surface_vs_PC':old.surface(pc,source['F'],p,f,20261228+si),'silhouette_vs_PC':{}}
  for yaw in old.views:
   sm,cl,wi,_=old.raster(lib,pc,source['F'],yaw);cm,cl,wi,_=old.raster(lib,p,f,yaw);r['C']['silhouette_vs_PC'][str(yaw)]=old.score(sm,cm)
   for mode,img in [('clay',cl),('wire',wi),('mask',cm.astype('u1')*255)]:Image.fromarray(img).save(F/f'C-{s}-{yaw}-{mode}.png')
   Image.fromarray(sm.astype('u1')*255).save(F/f'source-{s}-{yaw}-mask.png')
  r['regions']={n:region_measure(source,m,s,20261228+si*10)for n,m in [('A',A),('C',C)]};report['states'][s]=r
  print(s,'RMS',r['A_original']['surface_vs_PC']['RMS_mm'],r['C']['surface_vs_PC']['RMS_mm'],'pairs new',r['C']['new_source_pair_ids'],'lost',r['C']['lost_source_pair_ids'],flush=True)
 def agg(n):
  q=[r[n]for r in report['states'].values()];return {'mean_sampled_RMS_mm':float(np.mean([x['surface_vs_PC']['RMS_mm']for x in q])),'mean_mask_IoU':float(np.mean([v['IoU']for x in q for v in x['silhouette_vs_PC'].values()])),'mean_contour_px':float(np.mean([v['symmetric_contour_px']for x in q for v in x['silhouette_vs_PC'].values()]))}
 a,c=agg('A_original'),agg('C');report['aggregate']={'A':a,'C':c,'relative_RMS_gain':1-c['mean_sampled_RMS_mm']/a['mean_sampled_RMS_mm'],'regions_mean':{n:{reg:{k:float(np.mean([x['regions'][n][reg][k]for x in report['states'].values()]))for k in ['source_to_candidate_RMS_mm','bidirectional_RMS_mm','normal_mean_deg','normal_p95_deg']}for reg,_ in region}for n in ('A','C')}}
 red=json.load(open(D/'reduction-receipt.json'));g={'budget':red['target_reached'],'protected_and_attributes_exact':red['all_protected_directed_faces_exact']and red['all_locked_vertices_retained']and report['readback']['all_four_UV_corners_exact']and report['readback']['all_source_position_and_normal_corner_exact']and report['readback']['source_morph_P_and_N_channels_exact']==98 and all(z==0 for z in report['exact_retained_poses'].values()),'source_topology_all_states':all(all(x['C']['topology'][k]==prev['state_metrics'][s]['PC-original-copy']['topology'][k]for k in ['boundary','nonmanifold','same_dir_shared','degenerate','duplicates','Euler'])for s,x in report['states'].items()),'zero_new_source_face_pair_ids':all(x['C']['new_source_pair_ids']==0 for x in report['states'].values()),'mean_IoU_not_below_A':c['mean_mask_IoU']>=a['mean_mask_IoU'],'mean_RMS_gain_at_least_10pct':report['aggregate']['relative_RMS_gain']>=.10,'mean_contour_not_above_A':c['mean_contour_px']<=a['mean_contour_px']}
 report['gates']={'numeric':g,'pass':all(g.values()),'qualitative':'Pending actual matched visual review; required separately.'};report['compute_seconds']=time.monotonic()-t;save(E/'result.json',report);print(report['gates'],report['aggregate'],flush=True)
if __name__=='__main__':main()
