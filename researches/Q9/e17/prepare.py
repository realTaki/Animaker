"""Exact native source subset with two true original cuffs; only visible masks/known cuff P/W and rig passed to fit."""
import sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
import render
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);E14=Path(sys.argv[2]);sys.path.insert(0,str(O));from reduce import repair,topo
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=np.load(O/'PC-source-private.npz');assert sha(O/'PC-source-private.npz')=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3';W,rep=repair(a);P,F=a['P'],a['F'];keep=(P[F,1].min(1)>=.69)&(P[F,1].max(1)<=.975);assert keep.sum()==3198
origin=np.array([0.,.8325,.03]);u,iv=np.unique(F[keep],return_inverse=True);p=P[u]-origin;f=iv.reshape(-1,3);w=W[u]
s=importlib.util.spec_from_file_location('ring',E14/'fit.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);loops=m.loops(f);loops=sorted(loops,key=lambda i:p[i,1].mean());assert [len(z)for z in loops]==[50,72];assert all((w[z]>0).sum(1).max()<=4 for z in loops)
ctxu,ctxiv=np.unique(F[~keep],return_inverse=True);cp=P[ctxu]-origin;cf=ctxiv.reshape(-1,3);cw=W[ctxu]
obs=D/'observation';obs.mkdir();truth=D/'eval-private';truth.mkdir()
np.savez_compressed(truth/'source.npz',P=p,F=f,W=w,cuff0=loops[0],cuff1=loops[1],context_P=cp,context_F=cf,context_W=cw)
np.savez_compressed(obs/'rig-only.npz',bind=a['bind'],parent=a['parent'],joints=a['joints'],origin=origin)
np.savez_compressed(obs/'cuffs.npz',P0=p[loops[0]],P1=p[loops[1]],W0=w[loops[0]],W1=w[loops[1]])
r={'scope':'Actual source-known isolate gauge, exact two native nonplanar cuff P/W and bind rig, six actual calibrated masks. True source/interior/context private evaluator-only.','source_sha':sha(O/'PC-source-private.npz'),'source_T':len(f),'source_V':len(p),'cuff_counts':[50,72],'span_m':.36,'res':768,'train_views':[[n,0]for n in [0,30,60,90,120,150]],'held_views':[[15,0],[65,0],[105,0],[155,0],[35,20]],'rig_sha':sha(obs/'rig-only.npz'),'cuff_sha':sha(obs/'cuffs.npz'),'mask_hashes':{}}
for i,v in enumerate(r['train_views']):
 mask,cl,wi,_=render.render(p,f,*v,r['span_m'],r['res']);fn=obs/f'train-{i}-mask.png';Image.fromarray(mask.astype('u1')*255).save(fn);r['mask_hashes'][fn.name]=sha(fn)
 if i in (0,3):Image.fromarray(cl).save(obs/f'train-{i}-clay.png')
(obs/'packet.json').write_text(json.dumps(r,indent=2)+'\n')
(D/'source-receipt.json').write_text(json.dumps({'source_sha':r['source_sha'],'selected_native_T':len(f),'selected_native_V':len(p),'source_topology':topo(p,f),'source_private_sha':sha(truth/'source.npz'),'preserved_native_cuff_counts':[50,72],'max_cuff_native_weight_influences':max((w[z]>0).sum(1).max().item()for z in loops),'context_T':len(cf),'predeclared_original_face_vertex_y_range_m':[.69,.975]},indent=2)+'\n');print(r)
