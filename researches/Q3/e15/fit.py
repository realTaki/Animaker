"""Matched candidate construction uses only old train observations and source-free support."""
from pathlib import Path
import hashlib,json,sys,collections,time,os
import numpy as np
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E11_REPLAY']).resolve(strict=True);sys.path.insert(0,str(E/'frozen'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
# Reuse exact historical fit functions, not a new support operator.
ns={'__file__':str(E/'fit.py')};src=(E/'fit.py').read_text();exec(compile(src.split('p=argparse.ArgumentParser()')[0],str(E/'fit.py'),'exec'),ns)
support,farthest,envelope,export=[ns[k]for k in ('support','farthest','envelope','export')]
def sections(S,rows):
 z=S[:,2];zz=np.linspace(z.min(),z.max(),rows);V=[];records=[];prev=None
 for a in zz:
  idx=np.argsort(np.abs(z-a),kind='stable')[:18];q=S[idx];dz=q[:,2]-a;D=np.stack([np.ones(len(q)),dz],1);coef=np.linalg.solve(D.T@D+np.diag([0,1e-8]),D.T@q[:,:2]);X=q[:,:2]-dz[:,None]*coef[1];center=X.mean(0);C=X-center;_,Vects=np.linalg.eigh(C.T@C);axis=Vects[:,-1]
  if prev is None:
   if axis[np.argmax(np.abs(axis))]<0:axis=-axis
  elif axis@prev<0:axis=-axis
  prev=axis;normal=np.array([-axis[1],axis[0]]);u=C@axis;v=C@normal;us=np.quantile(u,[.05,.5,.95]);w=float(us[-1]-us[0]);assert w>1e-6 and np.isfinite(w);s=u/w;Z=np.stack([np.ones(len(u)),s,s*s],1);coef2=np.linalg.solve(Z.T@Z+np.diag([0,1e-5,1e-5]),Z.T@v);h=us/w;n=np.clip(coef2[0]+coef2[1]*h+coef2[2]*h*h,v.min(),v.max());xy=center[None]+us[:,None]*axis+n[:,None]*normal;V.append(np.c_[xy,np.full(3,a)]);records.append({'z_m':float(a),'rail_width_m':w,'center_bow_m':float(n[1]-(n[0]+n[2])*.5),'basis_xy':axis.tolist()})
 V=np.stack(V).reshape(-1,3);faces=[]
 for i in range(rows-1):
  for j in range(2):
   a=3*i+j;b=a+1;c=a+3;d=a+4
   faces.extend([(a,b,d),(a,d,c)] if (i+j)%2==0 else [(a,b,c),(b,d,c)])
 F=np.array(faces,np.int32);T=V[F];area=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)*.5;assert np.isfinite(V).all()and np.all(area>1e-12)
 edges=collections.Counter(tuple(sorted((int(a),int(b))))for t in F for a,b in zip(t,np.roll(t,-1)));assert max(edges.values())==2;assert sum(x==1 for x in edges.values())==2*(rows-1)+4
 return T,V,F,records

def run():
 packet=np.load(E/'train-visible-packet.npz',allow_pickle=False);cfg=json.loads((E/'camera.json').read_text());prior=json.loads((E/'fits/visible/fit.json').read_text());Aorig=np.load(E/'fits/visible/triangles.npy',allow_pickle=False);Iorig=np.load(E/'fits/visible/group-id.npy',allow_pickle=False);assert len(Aorig)==706
 O=H/'fit';assert not O.exists();O.mkdir(mode=0o700);st=time.perf_counter();P,L,rec=support(cfg,packet['mask128'],packet['visible_id128']);assert np.array_equal(P,np.load(E/'fits/proxy-points.npy',allow_pickle=False));A,I,rs=envelope(P,L);assert np.array_equal(A,Aorig)and np.array_equal(I,Iorig);assert len(A)==706
 aa=O/'A';bb=O/'B';aa.mkdir();bb.mkdir();np.save(aa/'triangles.npy',A,allow_pickle=False);np.save(aa/'group-id.npy',I,allow_pickle=False);export(aa/'model.obj',A,I)
 start=time.perf_counter();parts=[];ids=[];records=[];sample_digest={};unchanged=[]
 for g in range(1,8):
  q=P[L==g];S=q[farthest(q,120)];sample_digest[str(g)]=hashlib.sha256(S.tobytes()).hexdigest();x=A[I==g];cap=len(x)
  if g in (2,3,4):
   rows=cap//4+1;T,V,F,R=sections(S,rows);assert len(T)<=cap;np.savez_compressed(bb/f'rails-{g}.npz',vertices=V,faces=F);records.append({'target_id':g,'support_points':len(q),'exact_fps_samples':len(S),'sample_hash':sample_digest[str(g)],'A_triangles':cap,'B_triangles':len(T),'height_rows':rows,'sections':R,'section_vertices':len(V),'single_open_rectangular_boundary_edges':2*(rows-1)+4})
  else:T=x;assert np.array_equal(T,x);unchanged.append(g)
  parts.append(T);ids.extend([g]*len(T))
 B=np.concatenate(parts);J=np.array(ids,np.uint8);assert len(B)<=len(A)==706;assert all(np.array_equal(B[J==g],A[I==g])for g in unchanged)
 np.save(bb/'triangles.npy',B,allow_pickle=False);np.save(bb/'group-id.npy',J,allow_pickle=False);export(bb/'model.obj',B,J)
 receipt={'schema':'Q3-e15-thin-lock-fit-v1','source_train_packet_sha256':sha(E/'train-visible-packet.npz'),'camera_sha256':sha(E/'camera.json'),'old_fit_sha256':sha(E/'fits/visible/fit.json'),'same_proxy_exact':True,'same_original_A_exact':True,'same_support_stats':rec,'same_fps_samples_sha256':sample_digest,'A_triangles':len(A),'B_triangles':len(B),'unchanged_groups':unchanged,'targets':records,'original_A_arrays_sha256':[sha(aa/'triangles.npy'),sha(aa/'group-id.npy')],'B_arrays_sha256':[sha(bb/'triangles.npy'),sha(bb/'group-id.npy')],'recreate_A_and_support_wall_seconds':start-st,'B_sheet_construction_wall_seconds':time.perf_counter()-start,'fit_reads_only':'train visible IDs/silhouettes, prior frozen support and prior A candidate; no source triangle, native depth or held camera data'};(O/'fit-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n');print('A/B',len(A),len(B),'target',[(x['target_id'],x['A_triangles'],x['B_triangles'])for x in records],'wall',receipt['B_sheet_construction_wall_seconds'])
if __name__=='__main__':run()
