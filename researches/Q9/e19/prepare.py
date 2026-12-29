"""Isolated evaluator-only native source preparation. Only visible train depth, visible exterior face normal, exact native rim/rig released."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
import render
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);sys.path.insert(0,str(O));from reduce import repair,topo
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def main():
 t=time.monotonic();src=O/'PC-source-private.npz';assert sha(src)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'
 a=np.load(src);P,F=a['P'],a['F'];W,repair_rec=repair(a);origin=a['bind'][list(a['joints']).index('UpperArm_L'),:3,3];B=render.basis(45,0);X=(P-origin)@B;Q=X[F];cr=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);sel=(abs(Q[:,:,0])<=.07).all(1)&(abs(Q[:,:,1])<=.055).all(1)&(Q[:,:,2]>-.005).all(1)&(cr[:,2]>1e-10);assert sel.sum()==219
 e=np.vstack([F[sel][:,[0,1]],F[sel][:,[1,2]],F[sel][:,[2,0]]]);E,ix,ct=np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True);bd=e[ix[ct==1]];d={int(i):int(j)for i,j in bd};i=min(d);L=[i]
 while d[L[-1]]!=i:L.append(d[L[-1]]);assert len(L)<=len(bd)
 L=np.array(L);assert len(L)==len(bd)==57
 u,iv=np.unique(F[sel],return_inverse=True);cp,ci=np.unique(F[~sel],return_inverse=True);assert len(u)==139
 patch_top=topo(P[u],iv.reshape(-1,3));assert patch_top['Euler']==1 and patch_top['boundary']==57 and not any(patch_top[k] for k in ['nonmanifold','same_dir_shared','degenerate','duplicates'])
 edge={};normal=render.unit(cr)
 for fi,f in enumerate(F):
  if not sel[fi]:
   for s,z in zip(f,np.roll(f,-1)):edge.setdefault(tuple(sorted((s,z))),[]).append(fi)
 adj=[]
 for i,j in zip(L,np.roll(L,-1)):
  x=edge[tuple(sorted((i,j)))];assert len(x)==1;adj.append(x[0])
 adj=np.array(adj)
 cfg={'source_sha':sha(src),'scope':'Native shoulder exterior patch, known exact rim/rig and native visible depth oracle; candidate C additionally gets exterior-facing true native visible facet normal from actual training raster; no hidden interior truth released.','span_m':.19,'res':768,'train_views':[[25,10],[45,-10],[65,10]],'held_views':[[15,-14],[35,18],[55,-19],[75,15],[95,0]],'captures':{}}
 obs=D/'observation';obs.mkdir();ev=D/'eval-private';ev.mkdir()
 np.savez_compressed(ev/'source.npz',P=P[u]-origin,F=iv.reshape(-1,3),W=W[u],cuff=np.searchsorted(u,L),context_P=P[cp]-origin,context_F=ci.reshape(-1,3),context_W=W[cp])
 np.savez_compressed(obs/'rim-rig.npz',rim_P=P[L],rim_W=W[L],bind=a['bind'],parent=a['parent'],joints=a['joints'],origin=origin,chart_basis=B)
 # Qualify exterior face normal through actual source-visible pixel IDs. Only exterior face observed at sufficient non-grazing incidence is released.
 vc=np.zeros((len(L),len(cfg['train_views'])),'i4')
 for i,(yaw,pitch) in enumerate(cfg['train_views']):
  _,cl,wi,ids,dep,face=render.render(P-origin,F,yaw,pitch,cfg['span_m'],cfg['res'],owner=sel.astype('i4'))
  m=binary_erosion(ids==1,iterations=2);assert m.sum()>2000
  vb=render.basis(yaw,pitch)[:,2];incidence=normal[adj]@(B.T@vb)
  rows=np.bincount(face[face>=0],minlength=len(F));vc[:,i]=np.where(incidence>=.20,rows[adj],0)
  np.savez_compressed(obs/f'visible-{i}.npz',mask=m,depth=np.where(m,dep,0))
  Image.fromarray(cl).save(obs/f'context-{i}-private.png');Image.fromarray(np.where(ids==1,cl,245).astype('u1')).save(obs/f'visible-{i}-private.png')
  cfg['captures'][str(i)]={'valid_patch_px':int(m.sum()),'candidate_exterior_faces_visible':int((vc[:,i]>=4).sum()),'depth_sha':sha(obs/f'visible-{i}.npz'),'actual_patch_image_sha':sha(obs/f'visible-{i}-private.png'),'actual_context_image_sha':sha(obs/f'context-{i}-private.png')}
 ok=(vc.max(1)>=4)&(normal[adj,2]>=.25);tn=np.where(ok[:,None],normal[adj],0)
 np.savez_compressed(obs/'exterior-tangent.npz',edge=np.c_[np.arange(len(L)),np.roll(np.arange(len(L)),-1)],normal_local=tn,qualified=ok,visible_pixels=vc)
 cfg.update({'rim_rig_sha':sha(obs/'rim-rig.npz'),'tangent_sha':sha(obs/'exterior-tangent.npz'),'rim_count':len(L),'qualified_tangent_edges':int(ok.sum()),'tangent_rule':'>=4 visible exterior pixels in any fixed train view with cosine >=.20; local chart outward normal z>=.25. No hidden/unqualified exterior normals released.'})
 save(obs/'packet.json',cfg)
 r={'source_sha':cfg['source_sha'],'source_private_sha':sha(ev/'source.npz'),'observations_sha':sha(obs/'packet.json'),'original_source_T':len(F),'exact_rim_count':len(L),'source_topology':patch_top,'source_patch_size_mm':(1000*np.ptp(X[u,:2],axis=0)).tolist(),'context_T':int((~sel).sum()),'max_rim_weights':int((W[L]>0).sum(1).max()),'source_skin_repaired_elsewhere_count':len(repair_rec),'qualified_tangent_edges':int(ok.sum()),'source_visible_normal_candidate_edges':int((vc.max(1)>=4).sum()),'source_qualified':bool(ok.sum()>=.70*len(L)),'seconds':time.monotonic()-t}
 save(D/'source-receipt.json',r);print(json.dumps(r,indent=2));assert r['source_qualified'],'not enough actual visible exterior tangent support'
if __name__=='__main__':main()
