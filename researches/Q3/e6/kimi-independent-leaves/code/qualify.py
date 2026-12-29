from pathlib import Path
import os
import sys,json,io,hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy import ndimage
from PIL import Image,ImageDraw,ImageFont
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB;from render_views import Camera,raster,clay;from strict_crossing_gate import exact,cross_exact
D=Path(__file__).resolve().parent;p=Path(os.environ['ANIMAKE_KIMI_VRM']).resolve();sha=lambda k:hashlib.sha256(Path(k).read_bytes()).hexdigest();assert sha(p)=='27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb';m=PosedGLB(p);parts={a.name:a for a in m.parts()};d=m.doc;data={};allparts={};S=620
for n,j,nm,r in m.surfaces():
 k=r['material'];a=d['materials'][k];P=parts[nm].points;F=parts[nm].triangles;allparts[k]=(P,F)
 if k not in [3,5,10,17]:continue
 tex=a['pbrMetallicRoughness']['baseColorTexture'];tf=tex.get('extensions',{}).get('KHR_texture_transform',{});assert tf.get('offset',[0,0])==[0,0] and tf.get('scale',[1,1])==[1,1]
 UV=m.array(r['attributes']['TEXCOORD_0']);sr=d['textures'][tex['index']]['source'];bi=d['images'][sr]['bufferView'];bv=d['bufferViews'][bi];o=bv.get('byteOffset',0);img=Image.open(io.BytesIO(bytes(m.file.bin[o:o+bv['byteLength']]))).convert('RGBA');alpha=np.asarray(img)[:,:,3]/255
 u=np.unique(F);v,iv=np.unique(m.array(r['attributes']['POSITION'])[u],axis=0,return_inverse=True);ff=iv[np.searchsorted(u,F)];E=np.vstack([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]);nc,l=connected_components(coo_matrix((np.ones(len(E)),tuple(E.T)),shape=(len(v),len(v))).tocsr(),directed=False);sz=np.bincount(l[ff[:,0]]);order=sorted(range(nc),key=lambda i:(-sz[i],float(v[l==i,0].mean())));ll=np.zeros(nc,int);ll[order]=np.arange(1,nc+1);lab=ll[l[ff[:,0]]]
 assert k not in data
 data[k]=(P,F,UV,alpha,lab,sz[order])
face=data[3][0];lo=face.min(0);hi=face.max(0);C=(lo+hi)/2;span=max(np.ptp(face,axis=0))*1.55
ids=[76,78];hair=data[17];comp={};raw={};qual={};truth={}
for i in ids:
 P,F,U,A,lab,sz=hair;mask=lab==i;ff=F[mask];u,iv=np.unique(ff,return_inverse=True);v=P[u];f=iv.reshape(-1,3);uv=U[u];comp[i]=(v,f,uv,A)
 # Exact-position weld actual source topology for honest physical native topology audit.
 v0,q,rev=np.unique(v,axis=0,return_index=True,return_inverse=True);f0=rev[f];E=np.stack((f0[:,[0,1]],f0[:,[1,2]],f0[:,[2,0]]),axis=1).reshape(-1,2);E.sort(1);E,n=np.unique(E,axis=0,return_counts=True);vol=np.sum(np.einsum('ij,ij->i',v0[f0[:,0]],np.cross(v0[f0[:,1]],v0[f0[:,2]])))/6
 qual[i]={'T':len(f0),'V':len(v0),'span_mm':(np.ptp(v0,axis=0)*1000).tolist(),'boundary_edges':int((n==1).sum()),'nonmanifold':int((n>2).sum()),'Euler':len(v0)-len(E)+len(f0),'strict_self':len(exact(v0,f0,np.ones(len(f0),bool))),'signed_volume_mm3':float(vol*1e9)}
 truth[f'P{i}']=v0;truth[f'F{i}']=f0
print('target actual',qual,flush=True)
def render(c,part,choose=None):
 P,F,U,A,*_=part;F=F if choose is None else F[choose];h,b,near=raster(c(P),F,c.size,False);H,W=A.shape;hit=h>=0;y,x=np.where(hit);co=np.einsum('nij,ni->nj',U[F[h[y,x]]],b[y,x])
 px=np.clip(co[:,0]*W-.5,0,W-1);py=np.clip(co[:,1]*H-.5,0,H-1);x0=px.astype(int);x1=np.minimum(x0+1,W-1);y0=py.astype(int);y1=np.minimum(y0+1,H-1)
 vals=np.stack([A[y0,x0],A[y0,x1],A[y1,x0],A[y1,x1]],1);amin=np.zeros(h.shape);amax=np.zeros(h.shape);amin[y,x]=vals.min(1);amax[y,x]=vals.max(1);return h,near,amin,amax,clay(P,F,h,c)
rows=[];board=Image.new('RGB',(3*380,3*345+80),(246,243,237));g=ImageDraw.Draw(board);font=lambda s:ImageFont.load_default(size=s);g.text((8,6),'Private Kimi real adjacent near-brow leaves | source-only qualification',font=font(21),fill='#233846')
for j,yaw in enumerate((180,135,90)):
 c=Camera(C,span,yaw,0,size=(S,S));f,fd,fa,fx,fi=render(c,data[3]);b,bd,ba,bx,bi=render(c,data[5]);hb,db,ab,xb,ib=render(c,data[10]);hf,df,af,xf,if0=render(c,data[17])
 # actual source nearest hair and head, conservative alpha. Face/fixed hair nearest occlusion known; no target true depth used in fitting except deriving physical rendered source visibility/labels.
 all_near=np.maximum.reduce([fd,db,df]);fore=np.where((hf>=0)&(af>=.95),hair[4][np.maximum(hf,0)],0);front_visible=(df>=all_near-1e-10)&(fore>0)
 owner=np.where(front_visible,fore,0);obs={};col=fi.copy()
 for i,rgb in [(76,[76,176,216]),(78,[215,94,129])]:
  hh,dd,aa,ax,im=render(c,comp[i]);iso=(hh>=0)&(aa>=.95);vis=owner==i;rr=np.flatnonzero(iso.any(1));rv=np.flatnonzero(vis.any(1));cc=lambda m,ys:sum(int(np.count_nonzero(np.diff(np.flatnonzero(m[y]))>1)==0)for y in ys)
  obs[i]={'isolated_opaque_px':int(iso.sum()),'isolated_all_geom_px':int((hh>=0).sum()),'near_opaque_fraction':float(iso.sum()/(hh>=0).sum())if (hh>=0).any()else 0,'actual_visible_px':int(vis.sum()),'actual_visible_fraction':float(vis.sum()/iso.sum())if iso.any()else 0,'isolated_rows':len(rr),'isolated_single_run_rows':cc(iso,rr),'visible_rows':len(rv),'visible_single_run_rows':cc(vis,rv),'row_minmax':[int(rr.min()),int(rr.max())]if len(rr)else None,'visible_row_minmax':[int(rv.min()),int(rv.max())]if len(rv)else None}
  col[vis]=rgb
  # actual training images source visible mask and oracle isolate, preserved privately only
  raw[f'iso{i}_{yaw}']=iso;raw[f'vis{i}_{yaw}']=vis
  tile=Image.fromarray(im);yy,xx=np.where(iso);bb=(max(0,xx.min()-15),max(0,yy.min()-15),min(S,xx.max()+16),min(S,yy.max()+16));tile=tile.crop(bb);tile.thumbnail((340,300));board.paste(tile,(380*(1 if i==76 else 2)+20,j*345+70))
 allsrc=(hf>=0)&(af>=.95);crop=Image.fromarray(col);crop=crop.crop((S//2-125,S//2-170,S//2+175,S//2+125));crop.thumbnail((350,310));board.paste(crop,(12,j*345+70));g.text((10,j*345+50),f'{yaw}° actual visible source owners | 76 image isolate | 78 image isolate',font=font(13),fill='#243949')
 rows.append({'yaw':yaw,'targets':obs});print(yaw,obs,flush=True)
Path('qualification.json').write_text(json.dumps({'source':'Kimi','source_sha256':sha(p),'camera':{'center_m':C.tolist(),'span_m':span,'size':S},'targets':qual,'train_views':rows},indent=2))
np.savez_compressed('private-qual-masks.npz',**raw);np.savez_compressed('private-native-targets.npz',**truth);board.save('private-source-qualified.jpg',quality=92)
