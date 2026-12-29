"""Source-only native actual observation qualification. Candidate fitter has no raw source input."""
from pathlib import Path
import sys,json,hashlib,importlib.util,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;ROOT=Path(__import__('os').environ['ANIMAKE_NATIVE_ROOT']);qa=Path(__import__('os').environ['ANIMAKE_QA']);old=Path(__import__('os').environ['ANIMAKE_HAIR_INVENTORY']);sys.argv=[sys.argv[0],str(ROOT),str(qa)];sp=importlib.util.spec_from_file_location('audit',old/'inventory.py');au=importlib.util.module_from_spec(sp);sp.loader.exec_module(au);sys.path.insert(0,str(qa));from render_views import Camera,raster,clay;from strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();S=512;start=time.monotonic();spec=au.cfg['sources']['Akari-Kira'];path=ROOT/spec['path'];assert au.sha(path)==spec['sha256']=='a1e886307bcaa2753e0e2377eb06c7eeedf47a01a2d4198b25a098695e69c27c';m=au.PosedGLB(path);P,Q,F,J,W,M,pr=au.selected(m,spec['materials'],spec);V,Vw,G,iv=au.weld(P,Q,F,0.);nc,l=au.vcomp(G,len(V));sz=np.bincount(l[G[:,0]]);order=sorted(range(nc),key=lambda i:(-sz[i],float(V[l==i,0].mean())));cl=np.full(nc,-1);cl[order]=np.arange(1,nc+1);labels=cl[l[G[:,0]]]
# Actual source native target and actual non-target structure as evaluator only. Canonical actual source physical labels.
raw={};ctx=[];ff=[];off=0;parts={a.name:a for a in m.parts()};allnames=[f'hair-{k}'for k in range(1,nc+1)];ctxlabels=[]
for n,_,q,r in m.surfaces():
 if r['material'] in spec['materials']:continue
 pp=parts[q];ctx.append(pp.points);ff.append(pp.triangles+off);off+=len(pp.points);ctxlabels.extend([len(allnames)+1]*len(pp.triangles));allnames.append(q)
cp=np.vstack([Vw,*ctx]);cf=np.vstack([G,*[x+len(Vw)for x in ff]]);alllab=np.r_[labels,ctxlabels].astype(int)
base=D/'observed';base.mkdir(exist_ok=True);priv=D/'evaluator-private';priv.mkdir(exist_ok=True);rows=[];out=[]
for k in [9,13]:
 obs=base/f'id{k}';obs.mkdir(exist_ok=True);pv=priv/f'id{k}';pv.mkdir(exist_ok=True)
 f0=G[labels==k];u,ix=np.unique(f0,return_inverse=True);p=Vw[u];f=ix.reshape(-1,3);assert len(f)==580;other=alllab!=k;g=cf[other];ul,ic=np.unique(g,return_inverse=True);hp=cp[ul];hf=ic.reshape(-1,3);hl=alllab[other];top=au.topo(p,f);selfn=len(exact(p,f,np.ones(len(f),bool)));center=(p.max(0)+p.min(0))/2;span=float(np.ptp(p,axis=0).max()*1.18);pix=span/S;truthpath=pv/'native-and-context.npz';np.savez_compressed(truthpath,P=p,F=f,context_P=hp,context_F=hf,context_label=hl,context_names=np.asarray(allnames),label=k)
 data=[];cams=[];views=[];files={};table=[]
 for yaw in [0,270,315]:
  c=Camera(center,span,yaw,0,size=(S,S));cams.append(c.describe());h,_,de=raster(c(p),f,c.size,False);hc,_,dc=raster(c(hp),hf,c.size,False);iso=h>=0;vis=iso&(de>dc+1e-8);rr=np.flatnonzero(iso.any(1));single=sum(int(np.sum(np.diff(np.flatnonzero(iso[y]))>1)==0)for y in rr);views.append({'yaw':yaw,'observed_isolated_pixels':int(iso.sum()),'geometric_context_visible_fraction':float(vis.sum()/iso.sum()),'single_run_rows_fraction':single/len(rr),'source_rows':len(rr)})
  z=obs/f'mask-{yaw}.png';Image.fromarray(iso.astype('u1')*255).save(z);files[z.name]=sha(z);Image.fromarray(vis.astype('u1')*255).save(pv/f'visible-{yaw}.png')
  im=clay(hp,hf,hc,c);a=clay(p,f,h,c);im[vis]=a[vis]*.25+np.array([54,176,214])*.75;data.append((iso,vis,im,a))
 common=np.flatnonzero(np.logical_and.reduce([u[0].any(1)for u in data]));lo,hi=int(common.min()),int(common.max());actual=np.rint(np.linspace(lo+1,hi-1,16)).astype(int);allrows=np.r_[lo,actual,hi]
 for r in allrows:
  bounds=[]
  for (iso,_,_,_),c in zip(data,cams):
   xx=np.flatnonzero(iso[r]);bounds.append([float((xx.min()-S/2)*pix*1000),float((xx.max()+1-S/2)*pix*1000)]if len(xx)else None)
  table.append({'image_row':int(r),'relative_y_mm':float((S/2-r-.5)*pix*1000),'observed_intervals_mm':bounds})
 # Source-side qualification of actual observations only. Original target coordinates and context not emitted to fitting packet.
 gates={'source_closed_euler2_finite_nondegenerate':top['boundary']==0 and top['nonmanifold']==0 and top['degenerate']==0 and top['Euler']==2 and top['edge_islands']==1 and np.isfinite(p).all(),'source_zero_strict_own':selfn==0,'source_train_single_interval':all(v['single_run_rows_fraction']>=.98 for v in views),'source_true_context_visible':all(v['geometric_context_visible_fraction']>=.5 for v in views),'common_y_unique':len(common)>=150 and len(set(actual.tolist()))==16 and all(r in common for r in allrows),'orthogonal_widths':all(r['observed_intervals_mm'][i]is not None and r['observed_intervals_mm'][i][1]-r['observed_intervals_mm'][i][0]>.5 for r in table[1:-1]for i in [0,1])}
 packet={'source_sha256':spec['sha256'],'target_id':k,'camera':cams,'mask_hashes':files,'point_observations':table,'point_units':'Relative calibrated mm from known camera target; y from top to bottom as image rows increase. Actual 2D source silhouette pixel intervals, not native target coordinates/depth. First/last rows apparent cap center proxies.'}
 (obs/'packet.json').write_text(json.dumps(packet,indent=2))
 rows.append({'target_id':k,'source_native_topology':top,'source_native_strict_self':selfn,'source_true_context_visibility':views,'common_rows':len(common),'gates':{a:bool(b)for a,b in gates.items()},'passed':all(gates.values()),'true_private_sha256':sha(truthpath),'observation_sha256':sha(obs/'packet.json')});out.append((k,center,span,data,actual))
 print(k,rows[-1],flush=True)
 board=Image.new('RGB',(3*S,S+55),(243,240,235));dr=ImageDraw.Draw(board);dr.text((10,8),f'Actual Akari-Kira independent source lock {k} | source-only observation qualification',fill='#243847',font=ImageFont.load_default(size=22))
 for j,(iso,vis,im,a)in enumerate(data):
  v=Image.fromarray(im.copy());dd=ImageDraw.Draw(v)
  for r in actual:
   x=np.flatnonzero(iso[r]);dd.line((x.min(),int(r),x.max(),int(r)),fill='#f8e5ad',width=1)
  board.paste(v,(j*S,55))
 board.save(pv/'source-visible-observation-board.jpg',quality=89)
d={'source_sha256':spec['sha256'],'status':'PASS'if all(r['passed']for r in rows)else 'STOP','actual_targets':rows,'capture_seconds':time.monotonic()-start,'repo_source_pin':__import__('subprocess').check_output(['git','-C',str(qa.parent.parent),'rev-parse','HEAD'],text=True).strip()};(D/'qualification.json').write_text(json.dumps(d,indent=2))
