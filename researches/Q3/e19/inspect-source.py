"""Private actual source qualification, read-only original Karyl, no fitted geometry."""
import sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);SOURCE=Path(sys.argv[2]);qa=Path(sys.argv[3]);sys.argv=[sys.argv[0],str(SOURCE.parent),str(qa)]
s=importlib.util.spec_from_file_location('audit',O/'native_hair_audit.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
s=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert s(SOURCE)=='a6082bd0498c20415181bec04835ce9c009e9c125a7462e7cc524f07c51c0433'
g=m.PosedGLB(SOURCE);parts={x.name:x for x in g.parts()};P,Q,F,J,W,mats,fr=m.selected_data(g,'Karyl',parts);V,Vw,G,rev=m.weld(P,Q,F,0.);nc,l=m.vcomponents(G,len(V));sz=np.bincount(l[G[:,0]]);order=sorted(range(nc),key=lambda i:(-sz[i],float(V[l==i,0].mean())));cl=np.full(nc,-1);cl[order]=np.arange(1,nc+1);labels=cl[l[G[:,0]]]
# Source exact closed edge-connected subcomponents of the previously inspected native L tail.
lib=m.initlib();out=[]
for mass in [2,6]:
 f=G[labels==mass];n,ls,ed,co=m.ecomponents(f)
 for k in sorted(range(n),key=lambda k:-np.sum(ls==k)):
  ff=f[ls==k];uu,iv=np.unique(ff,return_inverse=True);pp=Vw[uu];ff=iv.reshape(-1,3);t=m.topology(pp,ff)
  if t['T']<100:continue
  center=(pp.min(0)+pp.max(0))*.5;span=max(np.ptp(pp,axis=0)) * 1.16;S=440
  N=np.zeros_like(pp);cr=np.cross(pp[ff[:,1]]-pp[ff[:,0]],pp[ff[:,2]]-pp[ff[:,0]])
  for i in range(3):np.add.at(N,ff[:,i],cr)
  light=m.unit(np.array([-.4,.65,1.]));F0=np.ascontiguousarray(ff,'i4');owner=np.ones(len(F0),'i4')
  r={'mass':mass,'edge_T':len(ff),'topology':t,'height_mm':float(np.ptp(pp[:,1])*1000),'horizontal_extent_mm':(np.ptp(pp[:,[0,2]],axis=0)*1000).tolist(),'strict_source_pairs':len(m.exact(pp,ff,np.ones(len(ff),bool))),'private_views':{}}
  for yaw in [0,90]:
   B=m.basis(yaw,0);X=(pp-center)@B;X[:,:2]*=S/span;X[:,1]*=-1;X[:,:2]+=S/2;X=np.ascontiguousarray(X);n0=np.ascontiguousarray(m.unit(N)@B);fn=np.ascontiguousarray(m.unit(cr)@B);dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');face=ids.copy();ims=[np.full((S,S),245,'u1')for _ in range(3)];lib.raster(S,m.ptr(X),m.ptr(n0),m.ptr(fn),m.ptr(F0),len(F0),m.ptr(owner),m.ptr(light),.38,.62,.62,.57,m.ptr(dep),m.ptr(ids),m.ptr(face),*[m.ptr(a)for a in ims])
   for kind,img in [('clay',ims[0]),('wire',ims[2])]:
    path=D/f'preflight-{mass}-{len(ff)}-{yaw}-{kind}.png';Image.fromarray(img).save(path);r['private_views'][f'{yaw}-{kind}']=s(path)
  # True topology only; whether fixed horizontal slicing yields one closed contour is source qualification,
  # not shape observations for fit. Use exact actual samples inside native source min/max Y.
  secs=[]
  for u in np.linspace(.05,.95,19):
   center=np.array([0.,pp[:,1].min()+u*np.ptp(pp[:,1]),0.]);sec=m.section(pp,ff,center,np.array([0.,1.,0.]));secs.append(None if sec is None else [sec['contour_components'],sec['closed_degree2_components']])
  r['horizontal_slice_support']={'stations':19,'single_closed':sum(x==[1,1]for x in secs),'section_counts':secs};out.append(r)
font=lambda size:ImageFont.load_default(size=size);sz=220;im=Image.new('RGB',(4*sz+16,len(out)*(sz+26)+60),'#f7f4ee');d=ImageDraw.Draw(im);d.text((10,8),'Private Karyl actual isolated native tail shells (source qualification only)',font=font(22),fill='#203240')
for i,r in enumerate(out):
 y=52+i*(sz+26);d.text((10,y),f"Native vertex mass {r['mass']} | edge shell {r['edge_T']}T | source strict pairs {r['strict_source_pairs']} | one closed slice {r['horizontal_slice_support']['single_closed']}/19",font=font(14),fill='#203240')
 for j,(a,kind)in enumerate([(0,'clay'),(90,'clay'),(0,'wire'),(90,'wire')]):p=D/f"preflight-{r['mass']}-{r['edge_T']}-{a}-{kind}.png";im.paste(Image.open(p).convert('RGB').resize((sz,sz),Image.Resampling.LANCZOS),(8+j*sz,y+23))
im.save(D/'private-source-qualification.jpg',quality=91,subsampling=0);(D/'source-qualification.json').write_text(json.dumps({'actual_source_sha':s(SOURCE),'scope':'Private source only. Original native mesh unchanged, no fitted geometry. Two source training axes examined (no held angles).', 'source_shells':out},indent=2)+'\n');print([(r['mass'],r['edge_T'],r['strict_source_pairs'],r['horizontal_slice_support']['single_closed'],r['height_mm'])for r in out])
