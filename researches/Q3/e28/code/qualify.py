"""Private exact legal-source selection and two orthogonal source owner views; no candidate, no held."""
from pathlib import Path
import os
import sys,hashlib,json,importlib.util
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;ROOT=Path(os.environ['ANIMAKE_MIRY_VRM']).resolve().parent;qa=Path(os.environ['ANIMAKE_REPO']).resolve()/'base/qa';sys.argv=[sys.argv[0],str(ROOT),str(qa)];sp=importlib.util.spec_from_file_location('audit',D/'source-audit-adapter.py');au=importlib.util.module_from_spec(sp);sp.loader.exec_module(au);sys.path.insert(0,str(qa));from render_views import Camera,raster,part_colours;from posed_glb import PosedGLB
id='Miry-imagine-anime';spec=au.cfg['sources'][id];p=ROOT/spec['path'];assert au.sha(p)==spec['sha256']=='efdfc7e11e26dbfb5ca21c6d2ffef9037a120b0f463b21b3f9cd7b7411579b23';m=PosedGLB(p);X,Q,F,J,W,M,pr=au.selected(m,spec['materials'],spec);V,Vw,G,rev=au.weld(X,Q,F,0.);nc,l=au.vcomp(G,len(V));sz=np.bincount(l[G[:,0]]);order=sorted(range(nc),key=lambda i:(-sz[i],float(V[l==i,0].mean())));cl=np.full(nc,-1);cl[order]=np.arange(1,nc+1);labels=cl[l[G[:,0]]];assert len(G)==20688 and nc==70
# exact source prior inventory IDs unchanged; source file immutable private. For qualification only, compiled actual full group owner views in two observed orthogonal directions.
B0=(Vw.min(0)+Vw.max(0))/2;span=max(np.ptp(Vw,axis=0))*1.15;cameras={};pal=part_colours(nc+1);W0=768;out=[];fonts=lambda q:ImageFont.load_default(size=q)
im=Image.new('RGB',(2*W0+10,W0+95),(246,243,236));dr=ImageDraw.Draw(im);dr.text((6,4),'Private source-only native hair owner audit | Miry-imagine-anime / akanq (miry)',font=fonts(25),fill='#243644');dr.text((6,37),'Actual physically welded mass IDs; 70 native masses. Colors are IDs, not source material. Training views only.',font=fonts(15),fill='#243644')
for j,yaw in enumerate([180,90]):
 c=Camera(B0,span,yaw,0,size=(W0,W0));hit,_,_=raster(c(Vw),G,c.size,False);own=labels[np.maximum(hit,0)];col=np.full((W0,W0,3),248,np.uint8);col[hit>=0]=pal[own[hit>=0]];img=Image.fromarray(col);dd=ImageDraw.Draw(img)
 for k in range(1,nc+1):
  mask=(hit>=0)&(own==k);yy,xx=np.where(mask);n=int(mask.sum())
  if n<150:continue
  # annotate near mass visible pixel nearest median to avoid label far from support.
  at=np.argmin((xx-np.median(xx))**2+(yy-np.median(yy))**2);a,b=int(xx[at]),int(yy[at]);dd.text((a,b),str(k),font=fonts(14),fill='white',stroke_width=2,stroke_fill='black')
  cameras.setdefault(str(yaw),{})[str(k)]={'visible_px':n,'xy_median_px':[float(np.median(xx)),float(np.median(yy))]}
 img.save(D/f'private-full-owner-{yaw}.png');im.paste(img,(5+j*W0,94));dr.text((5+j*W0,66),str(yaw)+'° training',font=fonts(16),fill='#243644')
for k in range(1,nc+1):
 f=G[labels==k];u,iv=np.unique(f,return_inverse=True);v=Vw[u];f=iv.reshape(-1,3);t=au.topo(v,f);out.append({'id':k,'topology':t,'bbox_min_m':v.min(0).tolist(),'bbox_max_m':v.max(0).tolist(),'center_m':v.mean(0).tolist(),'native_extent_mm':(np.ptp(v,axis=0)*1000).tolist(),'actual_2_view_visible':{yaw:r.get(str(k))for yaw,r in cameras.items()}})
im.save(D/'private-native-owner-qualification.jpg',quality=92,subsampling=0);(D/'source-qualification.json').write_text(json.dumps({'source_sha':au.sha(p),'attribution':'akanq / miry <33; https://hub.vroid.com/en/characters/2559283927530836058/models/1855567513615907649','scope':'Private noncommercial source qualification only. Creator formal personal nonprofit scope, modify and redistribute allowed, credit required; no public original source or derived geometry or images. Source main hair material16, exact prior physical mass ID policy. Two observed orthogonal training views 180/90, actual geometry only evaluator/selection. Not semantic braid count.','source_materials':spec['materials'],'center_m': B0.tolist(),'span_m':span,'source_components':out,'training_views':[180,90]},indent=2));print('source sha',au.sha(p),'T',len(G),'exact masses',nc)
