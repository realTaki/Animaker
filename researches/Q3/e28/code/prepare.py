"""Private source observation packet only. Actual source isolated and grouped visible owner masks in exactly two orthogonal train views. Source raw evaluator bytes isolated from fitter."""
from pathlib import Path
import os
import sys,hashlib,json,importlib.util
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;ROOT=Path(os.environ['ANIMAKE_MIRY_VRM']).resolve().parent;qa=Path(os.environ['ANIMAKE_REPO']).resolve()/'base/qa';sys.argv=[sys.argv[0],str(ROOT),str(qa)];sp=importlib.util.spec_from_file_location('audit',D/'source-audit-adapter.py');au=importlib.util.module_from_spec(sp);sp.loader.exec_module(au);sys.path.insert(0,str(qa));from render_views import Camera,raster
spec=au.cfg['sources']['Miry-imagine-anime'];path=ROOT/spec['path'];assert au.sha(path)==spec['sha256']=='efdfc7e11e26dbfb5ca21c6d2ffef9037a120b0f463b21b3f9cd7b7411579b23';m=au.PosedGLB(path);P,Q,F,J,W,M,pr=au.selected(m,spec['materials'],spec);V,Vw,G,iv=au.weld(P,Q,F,0.);nc,l=au.vcomp(G,len(V));sz=np.bincount(l[G[:,0]]);order=sorted(range(nc),key=lambda i:(-sz[i],float(V[l==i,0].mean())));cl=np.full(nc,-1);cl[order]=np.arange(1,nc+1);labels=cl[l[G[:,0]]];assert nc==70
pick=[2,4,6,29];q=json.load(open(D/'source-group-qualification.json'));assert q['group_ids_examined']==pick;center=np.array(q['camera_center_m']);span=q['picture_height_m'];S=q['actual_size'];out=D/'train';out.mkdir(exist_ok=True);priv=D/'evaluator-private';priv.mkdir(exist_ok=True);pick_data={};raw={};ps=[];ff=[];oo=[];off=0
for k in range(1,nc+1):
 f=G[labels==k];u,iv=np.unique(f,return_inverse=True);v=Vw[u];f=iv.reshape(-1,3);raw[f'p{k}']=v;raw[f'f{k}']=f
 if k in pick:pick_data[k]=(v,f);ps.append(v);ff.append(f+off);oo.extend([k]*len(f));off+=len(v)
# preserve actual rest face/head/body physical context as evaluator-only whole source. No target source geometry in train packet.
bodyparts={x.name:x for x in m.parts()};other=[]
for j,_,n,p in m.surfaces():
 if p['material'] in spec['materials']:continue
 b=bodyparts[n];u,iv=np.unique(b.triangles,return_inverse=True);key=len(other);raw[f'cp{key}']=b.points[u];raw[f'cf{key}']=iv.reshape(-1,3);other.append({'key':key,'part':n,'material':m.doc['materials'][p['material']].get('name','')})
raw['source_center']=center;raw['source_span']=np.array(span);np.savez_compressed(priv/'actual-source-and-context.npz',**raw);(priv/'context-roster.json').write_text(json.dumps({'native_other_parts':other,'native_other_hair_mass_ids':[i for i in range(1,71)if i not in pick]},indent=2))
a=np.vstack(ps);f=np.vstack(ff);owner=np.array(oo);files=[]
for yaw in (180,90):
 c=Camera(center,span,yaw,0,size=(S,S));h,_,_=raster(c(a),f,c.size,False);o=np.zeros(c.size,'u1');mask=h>=0;o[mask]=owner[h[mask]];p=out/f'group-id-{yaw}.png';Image.fromarray(o).save(p);files.append(p)
 for k,(P,F)in pick_data.items():
  h,_,_=raster(c(P),F,c.size,False);p=out/f'id{k}-iso-{yaw}.png';Image.fromarray((h>=0).astype('u1')*255).save(p);files.append(p)
receipt={'source_sha256':spec['sha256'],'source_attribution':'akanq / miry <33; https://hub.vroid.com/en/characters/2559283927530836058/models/1855567513615907649','scope':'Actual two orthogonal isolated component masks (oracle native segmentation) and actual composite visible group IDs in same metric cameras. Source group isolation and bounding box camera framing supplied prospectively; no raw coordinates/depth/normals in train packet, no source context/held. Private use only.','center_m':center.tolist(),'span_m':span,'size':S,'source_group':pick,'train_yaw':[180,90],'mask_files':{p.name:au.sha(p)for p in files},'metric_pixel_size_m':span/S};(out/'packet.json').write_text(json.dumps(receipt,indent=2));print('packet',au.sha(out/'packet.json'),'source evaluator bytes',au.sha(priv/'actual-source-and-context.npz'))
