"""Evaluator-only source and train visible depth capture; declared actual native rim and rig separately."""
import sys,json,time,hashlib,ctypes as Ct,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
import render
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);sys.path.insert(0,str(O));from reduce import repair,topo
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=np.load(O/'PC-source-private.npz');assert sha(O/'PC-source-private.npz')=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3';P,F=a['P'],a['F'];W,_=repair(a);Q=P[F];cr=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);sel=(abs(Q[:,:,0])<=.065).all(1)&(Q[:,:,1]>=.78).all(1)&(Q[:,:,1]<=.965).all(1)&(Q[:,:,2]>.035).all(1)&(cr[:,2]>1e-10);assert sel.sum()==1160
e=np.vstack([F[sel][:,[0,1]],F[sel][:,[1,2]],F[sel][:,[2,0]]]);E,ix,ct=np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True);bd=e[ix[ct==1]];d={int(i):int(j)for i,j in bd};i=min(d);L=[i]
while d[L[-1]]!=i:L.append(d[L[-1]]);assert len(L)<=len(bd)
L=np.array(L);assert len(L)==len(bd)==116
u,iv=np.unique(F[sel],return_inverse=True);cp,ci=np.unique(F[~sel],return_inverse=True);origin=np.array([0.,.8725,.075]);obs=D/'observation';obs.mkdir();ev=D/'eval-private';ev.mkdir()
# Exact source local disk topology and original unchanged context retained evaluator-only.
np.savez_compressed(ev/'source.npz',P=P[u]-origin,F=iv.reshape(-1,3),W=W[u],cuff=np.searchsorted(u,L),context_P=P[cp]-origin,context_F=ci.reshape(-1,3),context_W=W[cp])
np.savez_compressed(obs/'rim-rig.npz',rim_P=P[L],rim_W=W[L],bind=a['bind'],parent=a['parent'],joints=a['joints'],origin=origin)
cfg={'scope':'Source-visible native depth oracle and source-known exact native disk rim/rig. Actual full source context used for visibility; fit never reads source private geometry.','source_sha':sha(O/'PC-source-private.npz'),'span_m':.26,'res':768,'train_views':[[0,12],[-25,8],[25,8]],'held_views':[[-42,18],[42,-12],[0,-18],[-60,0],[60,0]],'source_T':1160,'rim_count':116,'rim_rig_sha':sha(obs/'rim-rig.npz'),'captures':{}}
for i,v in enumerate(cfg['train_views']):
 _,cl,wi,ids,dep,face=render.render(P-origin,F,*v,cfg['span_m'],cfg['res'],owner=sel.astype('i4'))
 mask=binary_erosion(ids==1,iterations=2);assert mask.sum()>1000
 np.savez_compressed(obs/f'visible-{i}.npz',mask=mask,depth=np.where(mask,dep,0))
 Image.fromarray(np.where(ids==1,cl,245).astype('u1')).save(obs/f'visible-{i}-private.png')
 cfg['captures'][str(i)]={'actual_eroded_valid_pixels':int(mask.sum()),'private_depth_sha':sha(obs/f'visible-{i}.npz'),'private_render_sha':sha(obs/f'visible-{i}-private.png')}
(obs/'packet.json').write_text(json.dumps(cfg,indent=2)+'\n')
r={'source_sha':cfg['source_sha'],'source_private_sha':sha(ev/'source.npz'),'source_T':1160,'source_V':len(u),'exact_rim_count':116,'context_T':len(F[~sel]),'source_topology':topo(P[u],iv.reshape(-1,3)),'actual_used_native_rim_max_weights':int((W[L]>0).sum(1).max()),'observation_sha':sha(obs/'packet.json')}
(D/'source-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(cfg,r)
