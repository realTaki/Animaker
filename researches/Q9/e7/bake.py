"""Deterministic same-target A/B/C real authored ribbon atlas. No pose/camera fit."""
from common import *
import math,collections
t0=time.monotonic();assert not (D/'bake-started.json').exists()
j,b,node,pr,a,F,rgb=source();z=np.load(D/'target-private.npz');fr=json.loads((D/'target-freeze.json').read_text())
assert sha(D/'target-private.npz')==fr['targetPrivateSHA']
ids=z['source_vertex_ids'];LF=z['F'];lab=z['source_island'];tisl=z['source_triangle_island'];Lisl=z['low_triangle_island'];world=z['source_world'];U=a['TEXCOORD_1'].astype(float);rawP=a['POSITION'].astype(float)
painted=np.array([x['painted'] for x in fr['islands']])
rad=PosedGLB(SOURCE);place=rad.world();skin=j['skins'][node['skin']];move=np.array([place[k]for k in skin['joints']])@rad.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
ww=a['WEIGHTS_0'].astype(float);jj=a['JOINTS_0'].astype(int);M=np.einsum('vj,vjab->vab',ww/ww.sum(1,keepdims=True),move[jj])
assert np.max(np.abs(np.einsum('vab,vb->va',M[:,:3,:3],rawP)+M[:,:3,3]-world))<1e-9
NW=unit(np.einsum('vab,vb->va',M[:,:3,:3],a['NORMAL'].astype(float)))
tri=world[F];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
area=np.bincount(tisl,area,minlength=len(painted));vis=z['view_visible'].sum(0)
weights=np.zeros(len(painted),float);weights[painted]=.5*(area[painted]/area[painted].sum()+vis[painted]/vis[painted].sum())
aspect=np.ones(len(painted))
for x in fr['islands']:
 k=x['id']
 if painted[k]:
  u=np.array(x['sourceUVSizePx'])
  aspect[k]=(u[0]+1)/(u[1]+1)
# deterministic maximal-rectangles packing with fixed pad4, no rotation. 
def pack(scale):
 g=CFG['padding_px'];size={}
 for k in range(len(painted)):
  if painted[k]:
   p=weights[k]*S*S*scale*scale
   size[k]=(max(4,int(round(np.sqrt(p*aspect[k])))),max(4,int(round(np.sqrt(p/aspect[k])))))
  else:size[k]=(2,2)
 free=[(0,0,S,S)];rect={}
 def contain(a,b):return a[0]<=b[0] and a[1]<=b[1] and a[0]+a[2]>=b[0]+b[2] and a[1]+a[3]>=b[1]+b[3]
 for k in sorted(size,key=lambda k:(-max(size[k]),-size[k][0]*size[k][1],-min(size[k]),k)):
  w,h=size[k];W,H=w+2*g,h+2*g
  q=[(min(r[2]-W,r[3]-H),max(r[2]-W,r[3]-H),r[1],r[0],i)for i,r in enumerate(free)if r[2]>=W and r[3]>=H]
  if not q:return None
  _,_,y,x,i=min(q);rect[k]=(x+g,y+g,w,h);new=[]
  for l,t,A,B in free:
   if l>=x+W or l+A<=x or t>=y+H or t+B<=y:new.append((l,t,A,B));continue
   if l<x:new.append((l,t,x-l,B))
   if l+A>x+W:new.append((x+W,t,l+A-x-W,B))
   if t<y:new.append((l,t,A,y-t))
   if t+B>y+H:new.append((l,y+H,A,t+B-y-H))
  new=list(dict.fromkeys(new))
  free=[a for i,a in enumerate(new) if not any(i!=k and contain(b,a)for k,b in enumerate(new))]
 return rect
lo,hi=0.,2.;chosen=None
for i in range(26):
 m=(lo+hi)/2;r=pack(m)
 if r is None:hi=m
 else:lo=m;chosen=r
assert chosen is not None
rects=chosen;g=CFG['padding_px'];occ=np.full((S,S),-1,int)
for k,(x,y,w,h)in rects.items():
 s=(slice(y-g,y+h+g),slice(x-g,x+w+g));assert (occ[s]<0).all();occ[s]=k
assert len(rects)==76
np.savez_compressed(D/'atlas-layout-private.npz',rect=np.array([rects[k]for k in range(len(painted))]),owner=occ,weights=weights,area=area,visibility=vis)
baked_lock={'scope':'Before baking and before any held capture, fixed low target + exact area/actual predeclared source training visibility pack. No tangent channel invented. Source world per selected native skin.','targetFreezeSHA':sha(D/'target-freeze.json'),'protocolSHA':sha(D/'protocol.json'),'bakeSourceSHA':sha(Path(__file__)),'layoutSHA':sha(D/'atlas-layout-private.npz'),'rects':{str(k):list(v)for k,v in rects.items()},'scale':lo,'used_padded_pixels':int((occ>=0).sum()),'world_normal_source_sha':harr(NW)}
(D/'bake-started.json').write_text(json.dumps(baked_lock,indent=2)+'\n')
print('PACK',lo,baked_lock['used_padded_pixels'],flush=True)
# Same source global mip prefilter; destination chart-isolated edge extension. A whole atlas is the
# genuine original downsample; B/C identical source per-chart reconstruction.
mm=mips(rgb);Atex=np.round(srgb(mm[1]).clip(0,1)*255).astype(np.uint8)
Btex=np.zeros((S,S,3),np.uint8);Ctex=Btex.copy();UVb=np.zeros_like(U[ids],np.float32)
stats=[];cov_tot=0;qual_tot=0;distance_all=[];dot_all=[]

def closest(x,tri):
 # Exact point-to-triangle closest candidates including in-face projection and three closed edges.
 # Shape x[A,3], tri[A,K,3,3]. Candidate returns bary[A,K,3], squared distances.
 A,B,C=tri[:,:,0],tri[:,:,1],tri[:,:,2];v=B-A;w=C-A;r=x[:,None]-A
 aa=(v*v).sum(2);bb=(w*w).sum(2);ab=(v*w).sum(2);vr=(v*r).sum(2);wr=(w*r).sum(2);den=aa*bb-ab*ab
 good=den>1e-24
 u=np.divide(bb*vr-ab*wr,den,out=np.zeros_like(den),where=good);t=np.divide(aa*wr-ab*vr,den,out=np.zeros_like(den),where=good)
 q=np.stack([1-u-t,u,t],2)
 dd=np.sum((np.einsum('akj,akjc->akc',q,tri)-x[:,None])**2,2);dd[~(good&(q>=0).all(2))]=np.inf
 for i,j in [(0,1),(1,2),(2,0)]:
  A=tri[:,:,i];v=tri[:,:,j]-A;ds=(v*v).sum(2);s=np.clip(np.divide(((x[:,None]-A)*v).sum(2),ds,out=np.zeros_like(ds),where=ds>1e-24),0,1)
  candidate=A+s[:,:,None]*v;d=np.sum((candidate-x[:,None])**2,2);better=d<dd
  bb=np.zeros_like(q);bb[:,:,i]=1-s;bb[:,:,j]=s;q[better]=bb[better];dd[better]=d[better]
 return q,dd
# per-chart source rectangular coordinates, low chart spans and actual source grid identity.
for k in range(len(painted)):
 v=np.flatnonzero(lab==k);u=U[v];minuv=u.min(0);maxuv=u.max(0);x,y,w,h=rects[k]
 low=np.flatnonzero(z['low_island']==k)
 if not painted[k]:
  q=sample_bilin(mm[0],minuv[None])[0];tile=np.tile(np.round(srgb(q).clip(0,1)*255).astype(np.uint8),(h,w,1));Btex[y-g:y+h+g,x-g:x+w+g]=Ctex[y-g:y+h+g,x-g:x+w+g]=np.pad(tile,((g,g),(g,g),(0,0)),mode='edge')
  UVb[low]=[(x+w/2)/S,(y+h/2)/S]
  stats.append({'id':k,'painted':False,'sourceRGB':np.round(srgb(q)*255).astype(int).tolist(),'layout':[x,y,w,h]});continue
 local=(U[ids[low]]-minuv)/(maxuv-minuv);UVb[low]=(np.array([x+.5,y+.5])+local*np.array([w-1,h-1]))/S
 PX=np.linspace(minuv[0],maxuv[0],w);PY=np.linspace(minuv[1],maxuv[1],h);uu,vv=np.meshgrid(PX,PY);query=np.c_[uu.ravel(),vv.ravel()]
 lod=max(0,float(np.log2(np.max((maxuv-minuv)*2048/np.maximum([w-1,h-1],1)))))
 inherited=sample_mip(mm,query,lod);mapped=inherited.copy()
 # Grid actual high triangle maps and exact coarse bary point at atlas pixel centre.
 cols=np.unique(u[:,0]);rows=np.unique(u[:,1]);gx=np.searchsorted(cols,u[:,0]);gy=np.searchsorted(rows,u[:,1]);grid=np.full((len(rows),len(cols)),-1,int);grid[gy,gx]=v
 fids=np.flatnonzero(tisl==k);tri0=F[fids];xy=np.zeros((len(U),2),int);xy[v]=np.c_[gy,gx];cell=xy[tri0].min(1);ci=cell[:,0]*(len(cols)-1)+cell[:,1];cc=fids[np.argsort(ci,kind='stable')].reshape(len(rows)-1,len(cols)-1,2)
 rr=np.unique(np.r_[np.arange(0,len(rows),2),len(rows)-1]);cs=np.unique(np.r_[np.arange(0,len(cols),2),len(cols)-1]);lowr=rows[rr];lowc=cols[cs]
 ix=np.clip(np.searchsorted(lowc,query[:,0],side='right')-1,0,len(lowc)-2);iy=np.clip(np.searchsorted(lowr,query[:,1],side='right')-1,0,len(lowr)-2)
 dx=(query[:,0]-lowc[ix])/(lowc[ix+1]-lowc[ix]);dy=(query[:,1]-lowr[iy])/(lowr[iy+1]-lowr[iy]);first=dx>=dy
 a0=grid[rr[iy],cs[ix]];a1=grid[rr[iy],cs[ix+1]];a2=grid[rr[iy+1],cs[ix+1]];a3=grid[rr[iy+1],cs[ix]]
 lv=np.stack([a0,np.where(first,a1,a2),np.where(first,a2,a3)],1)
 bw=np.stack([np.where(first,1-dx,1-dy),np.where(first,dx-dy,dx),np.where(first,dy,dy-dx)],1)
 lp=np.einsum('ij,ijk->ik',bw,world[lv]);ln=unit(np.einsum('ij,ijk->ik',bw,NW[lv]))
 hi1=np.clip(np.searchsorted(cols,query[:,0],side='right')-1,0,len(cols)-2);hj1=np.clip(np.searchsorted(rows,query[:,1],side='right')-1,0,len(rows)-2)
 good=np.zeros(len(query),bool);dist=np.full(len(query),np.nan);dots=np.full(len(query),np.nan);used=[]
 for st in range(0,len(query),4096):
  ns=min(st+4096,len(query));q=slice(st,ns)
  i,jj=hi1[q],hj1[q]
  cand=np.stack([cc[np.clip(jj+dy,0,len(rows)-2),np.clip(i+dx,0,len(cols)-2)]for dy in (-1,0,1)for dx in (-1,0,1)],1).reshape(-1,18)
  tri=F[cand];wt,ds=closest(lp[q],world[tri]);hn=unit(np.einsum('akj,akjc->akc',wt,NW[tri]));dot=np.einsum('akc,ac->ak',hn,ln[q]);compatible=(dot>=np.cos(np.deg2rad(45)))&(ds<=.002**2)
  pick=np.argmin(np.where(compatible,ds,np.inf),axis=1);ix=np.arange(len(pick));passed=compatible[ix,pick]
  selected=wt[ix,pick];uv=np.einsum('ij,ijk->ik',selected,U[tri[ix,pick]])
  good[q]=passed;dist[q]=np.where(passed,np.sqrt(ds[ix,pick]),np.nan);dots[q]=np.where(passed,dot[ix,pick],np.nan)
  m=sample_mip(mm,uv[passed],lod);mapped[st:ns][passed]=m;used.extend(cand[ix[passed],pick[passed]].tolist())
 tile0=np.round(srgb(inherited).clip(0,1)*255).astype(np.uint8).reshape(h,w,3);tile1=np.round(srgb(mapped).clip(0,1)*255).astype(np.uint8).reshape(h,w,3)
 Btex[y-g:y+h+g,x-g:x+w+g]=np.pad(tile0,((g,g),(g,g),(0,0)),mode='edge');Ctex[y-g:y+h+g,x-g:x+w+g]=np.pad(tile1,((g,g),(g,g),(0,0)),mode='edge')
 r={'id':k,'painted':True,'layout':[x,y,w,h],'sourceLod':lod,'sourceAreaM2ActualWorld':float(area[k]),'sourceVisibleCount':int(vis[k]),'paintedTexels':len(query),'qualified':int(good.sum()),'fallback':int((~good).sum()),'sourceTriangleCoverage':len(set(used))/len(fids),'distanceP95Mm':float(np.nanpercentile(dist,95)*1000)if good.any()else None,'normalAngleP95Degrees':float(np.nanpercentile(np.rad2deg(np.arccos(np.clip(dots[good],-1,1))),95))if good.any()else None}
 stats.append(r);cov_tot+=len(query);qual_tot+=int(good.sum());distance_all.extend(dist[good]);dot_all.extend(dots[good])
 print('chart',k,w,h,r['qualified'],len(query),flush=True)
for label,im in [('A',Atex),('B',Btex),('C',Ctex)]:Image.fromarray(im).save(D/f'{label}-atlas-private.png')
np.savez_compressed(D/'bake-private.npz',UV_B=UVb)
out={**baked_lock,'atlasSHA256':{k:sha(D/f'{k}-atlas-private.png')for k in 'ABC'},'UV_B_sha':harr(UVb),'actualUVTargetSameAcrossBC':True,'sourcePaintedTexelsTarget':cov_tot,'qualifiedTexels':qual_tot,'coverage':qual_tot/cov_tot,'qualifiedDistanceP95Mm':float(np.percentile(distance_all,95)*1000),'qualifiedNormalAngleP95':float(np.percentile(np.rad2deg(np.arccos(np.clip(dot_all,-1,1))),95)),'islands':stats,'seconds':time.monotonic()-t0}
(D/'bake-result.json').write_text(json.dumps(out,indent=2)+'\n')
print('TRANSFER',out['coverage'],out['qualifiedDistanceP95Mm'],out['qualifiedNormalAngleP95'],out['seconds'],flush=True)
