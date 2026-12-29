"""Actual source group qualification on training axes only, no fit or held. Restricted original source and derived pixels remain private."""
from pathlib import Path
import os
import sys,hashlib,json,importlib.util
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;ROOT=Path(os.environ['ANIMAKE_MIRY_VRM']).resolve().parent;qa=Path(os.environ['ANIMAKE_REPO']).resolve()/'base/qa';sys.argv=[sys.argv[0],str(ROOT),str(qa)];sp=importlib.util.spec_from_file_location('audit',D/'source-audit-adapter.py');au=importlib.util.module_from_spec(sp);sp.loader.exec_module(au);sys.path.insert(0,str(qa));from render_views import Camera,raster,clay;from strict_crossing_gate import exact,cross_exact;from posed_glb import PosedGLB
spec=au.cfg['sources']['Miry-imagine-anime'];path=ROOT/spec['path'];assert au.sha(path)==spec['sha256'];m=PosedGLB(path);P,Q,F,J,W,M,pr=au.selected(m,spec['materials'],spec);V,Vw,G,iv=au.weld(P,Q,F,0.);nc,l=au.vcomp(G,len(V));sz=np.bincount(l[G[:,0]]);order=sorted(range(nc),key=lambda i:(-sz[i],float(V[l==i,0].mean())));cl=np.full(nc,-1);cl[order]=np.arange(1,nc+1);labels=cl[l[G[:,0]]];assert nc==70
ids=[2,4,6,29];r=[];sel=[];off=0;PP=[];FF=[];oo=[];comps={};
for i in ids:
 f=G[labels==i];u,iv=np.unique(f,return_inverse=True);v=Vw[u];f=iv.reshape(-1,3);comps[i]=(v,f);PP.append(v);FF.append(f+off);oo.extend([i]*len(f));off+=len(v)
 topo=au.topo(v,f);sec=[]
 for frac in np.linspace(.05,.95,19):
  y=v[:,1].min()+frac*np.ptp(v[:,1]);s=au.section(v,f,np.array([0.,y,0.]),np.array([0.,1.,0.]));sec.append([s['contour_components'],s['closed_degree2_components']]if s else None)
 r.append({'id':i,'T':len(f),'V':len(v),'topology':topo,'true_source_horizontal_sections_single_closed':sum(s==[1,1]for s in sec),'true_source_horizontal_sections':sec,'source_strict_self_pairs':len(exact(v,f,np.ones(len(f),bool)))})
a=np.vstack(PP);b=np.vstack(FF);owner=np.array(oo);center=(a.min(0)+a.max(0))/2;span=max(np.ptp(a,axis=0))*1.14;S=512;palette={2:[88,182,78],4:[40,191,218],6:[161,94,200],29:[218,84,118]};tt=[];p0=Image.new('RGB',(4*350,617),(246,242,235));dr=ImageDraw.Draw(p0);font=lambda s:ImageFont.load_default(size=s);dr.text((6,6),'Private actual Miry four neighboring curved side locks | 180°, 90°',font=font(23),fill='#243644');dr.text((6,38),'Source qualification only. True physical masses 2 / 4 / 6 / 29, actual source group retained own shell. No validated braid claim.',font=font(14),fill='#243644')
for j,y in enumerate([180,90]):
 c=Camera(center,span,y,0,size=(S,S));h,w,z=raster(c(a),b,c.size,False);own=owner[np.maximum(h,0)];rgb=np.full((S,S,3),248,np.uint8)
 for i,col in palette.items():rgb[(h>=0)&(own==i)]=col
 im=Image.fromarray(rgb);im.save(D/f'private-group-{y}-owner.png');gray=Image.fromarray(clay(a,b,h,c));gray.save(D/f'private-group-{y}-clay.png');
 # actual visible IDs vs source-isolated per-member support from the two orthogonal same-axis renders only. Isolation is oracle segmentation ceiling, not hidden view geometry.
 row={'yaw':y,'full_group_px':int((h>=0).sum()),'members':{}}
 for i in ids:
  v,f=comps[i];hh,_,_=raster(c(v),f,c.size,False);ma=hh>=0;vi=(h>=0)&(own==i);row['members'][str(i)]={'visible_group_px':int(vi.sum()),'isolated_native_px':int(ma.sum()),'visible_group_coverage':float(vi.sum()/max(ma.sum(),1)),'source_visible_rows':int(vi.any(1).sum()),'source_isolated_rows':int(ma.any(1).sum())}
 for k,img in enumerate([im,gray]):p0.paste(img.resize((350,350),Image.Resampling.LANCZOS),(j*700+k*350,66))
 tt.append(row)
for j,i in enumerate(ids):
 v,f=comps[i];c=Camera(center,span,180,0,size=(S,S));h,_,_=raster(c(v),f,c.size,False);img=Image.fromarray(clay(v,f,h,c)).resize((190,190));p0.paste(img,(j*350+80,427));dr.text((j*350+7,414),f'{i} T{len(f)} source isolated front',font=font(13),fill='#243644')
p0.save(D/'private-group-source-qualification.jpg',quality=93,subsampling=0)
pairs=[]
for i,k in enumerate(ids):
 for j in ids[i+1:]:
  a0,f0=comps[k];a1,f1=comps[j];pairs.append({'id':[k,j],'strict_source_cross_pairs':len(cross_exact(a0,f0,a1,f1))})
res={'source_sha256':au.sha(path),'group_ids_examined':ids,'members':r,'true_native_actual_pair_crossings':pairs,'actual_two_view_group_visibility':tt,'camera_center_m':center.tolist(),'picture_height_m':span,'actual_size':S,'scope':'Two actual observed axes only; group qualification uses source topology and source membership as oracle selection. Source true geometry not fed to reconstruction fit. No public source, derivative or private images.'};(D/'source-group-qualification.json').write_text(json.dumps(res,indent=2));print('members',[(z['id'],z['T'],z['true_source_horizontal_sections_single_closed'],z['source_strict_self_pairs'])for z in r]);print('pairs',pairs);print('vis',tt)
