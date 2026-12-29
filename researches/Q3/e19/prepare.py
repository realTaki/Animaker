"""Original source only; isolate exact known native shell, evaluator-only geometry. Fit receives 4 real masks and shared gauge."""
import sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
import render
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);SOURCE=Path(sys.argv[2]);qa=Path(sys.argv[3]);sys.argv=[sys.argv[0],str(SOURCE.parent),str(qa)]
spec=importlib.util.spec_from_file_location('audit',O/'native_hair_audit.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(SOURCE)=='a6082bd0498c20415181bec04835ce9c009e9c125a7462e7cc524f07c51c0433'
g=m.PosedGLB(SOURCE);parts={x.name:x for x in g.parts()};P,Q,F,J,W,mats,fr=m.selected_data(g,'Karyl',parts);V,Vw,G,rev=m.weld(P,Q,F,0.);nc,l=m.vcomponents(G,len(V));sz=np.bincount(l[G[:,0]]);order=sorted(range(nc),key=lambda i:(-sz[i],float(V[l==i,0].mean())));cl=np.full(nc,-1);cl[order]=np.arange(1,nc+1);labels=cl[l[G[:,0]]];f=G[labels==2];n,ls,edge,ct=m.ecomponents(f);k=np.flatnonzero(np.bincount(ls)==986);assert len(k)==1;chosen=np.flatnonzero(labels==2)[ls==k[0]]
f=G[chosen];u,iv=np.unique(f,return_inverse=True);p=Vw[u];f=iv.reshape(-1,3);assert len(p)==495 and len(f)==986
# Original source context excludes selected native faces; keep actual source hair mass IDs and other same-mass shells separate.
keep=np.ones(len(G),bool);keep[chosen]=False;Fctx=G[keep];ids=labels[keep].copy();ids[ids==2]=20
# Head anatomical native selection; source context private to evaluator.
head=next(x['node'] for x in g.doc['extensions']['VRM']['humanoid']['humanBones'] if x['bone']=='head')
neck=next(x['node'] for x in g.doc['extensions']['VRM']['humanoid']['humanBones'] if x['bone']=='neck')
world=g.world();H=[]
for n,k,name,pr in g.surfaces():
 if pr.get('material')!=6:continue
 A=pr['attributes'];skin=g.doc['skins'][g.doc['nodes'][n]['skin']];j=np.asarray(skin['joints'])[g.array(A['JOINTS_0']).astype(int)];w=g.array(A['WEIGHTS_0']);ff=g.triangles(name,pr);pp=parts[name].points
 keep0=(pp[ff,1]>=world[neck][1,3]-1e-9).all(1)&(((w*(j==head)).sum(1)[ff])>=.5).all(1)
 uu,ii=np.unique(ff[keep0],return_inverse=True);H.append((pp[uu],ii.reshape(-1,3)))
assert len(H)==1;hp,hf=H[0]
center=(p.min(0)+p.max(0))*.5;span=1.16;S=1024;p-=center;cp=np.vstack([Vw,hp])-center;cf=np.vstack([Fctx,hf+len(Vw)]);cid=np.r_[ids,np.full(len(hf),99,int)]
np.savez_compressed(D/'source-private.npz',P=p,F=f,context_P=cp,context_F=cf,context_ID=cid)
obs=D/'observation';obs.mkdir();r={'source_sha':sha(SOURCE),'scope':'Actual source isolation oracle and common known metric framing; 4 level silhouette masks only, no source P/I, normals, depth, context, hidden geometry or held shape data to fitter.','source_shell_declared':{'vertex_mass':2,'closed_edge_shell_T':986},'span_m':span,'res':S,'train_views':[[0,0],[45,0],[90,0],[135,0]],'held_views':[[25,0],[70,0],[115,0],[160,0],[45,22]],'mask_hashes':{}}
for i,(a,b)in enumerate(r['train_views']):
 mask,cl,wi,_=render.render(p,f,a,b,span,S);fn=obs/f'train-{i}-mask.png';Image.fromarray(mask.astype('u1')*255).save(fn);r['mask_hashes'][fn.name]=sha(fn)
(obs/'packet.json').write_text(json.dumps(r,indent=2)+'\n');(D/'source-receipt.json').write_text(json.dumps({'source_sha':sha(SOURCE),'private_source_geometry_sha':sha(D/'source-private.npz'),'source_T':len(f),'source_V':len(p),'context_hair_and_head_T':len(cf),'private_gauge_center_sha':hashlib.sha256(center.astype('<f8').tobytes()).hexdigest(),'scope':'Private original source; isolated native edge shell, actual other hair and selected head context retained only evaluator.'},indent=2)+'\n');print(r)
