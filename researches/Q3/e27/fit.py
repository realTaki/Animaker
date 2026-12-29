"""Source-free real observed visual hull and matched ellipse vs convex directional support sections."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,time,hashlib
from pathlib import Path
D0=Path(__file__).resolve().parent;E=Path(sys.argv[1]);U=Path(sys.argv[2]);sys.path.insert(0,str(U/'scripts'));os.environ['HAIR_PROJECT']=str(E/'fit-input')
from base import *
from scipy.ndimage import distance_transform_edt,map_coordinates,gaussian_filter1d
from scipy.spatial import ConvexHull
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 start=time.monotonic();assert sha(E/'fit-input/work/masks.npy')=='5682724e54327dd50775aba3a7b6ca0bd0e34f37f6ba9bf29f1f354ba94f7067';assert sha(E/'fit-input/work/hair.npz')=='90e4af7770910a500cb39e6b68d06055b4756829ccadb3a2b4903de2f8891ade'
 M=np.load(R+'work/masks.npy',mmap_mode='r');assert M.shape==(192,512,512);cloud=np.load(R+'work/hair.npz')['P'].astype(float);lo=np.array(CFG['volume']['min']);hi=np.array(CFG['volume']['max']);s=.0025;DM=np.rint((hi-lo)/s).astype(int);ax=[lo[i]+s*(np.arange(DM[i])+.5)for i in range(3)]
 assert np.prod(DM)<=4000000;G=np.stack(np.meshgrid(*ax,indexing='ij'),-1).reshape(-1,3);v=np.ones(len(G),bool);c=np.ones(len(cloud),bool)
 def qualify(P,ids,sd,k):
  q,z=proj(P[ids],k);return (z>0)&(q[:,0]>=0)&(q[:,0]<=W-1)&(q[:,1]>=0)&(q[:,1]<=HH-1)&(map_coordinates(sd,[q[:,1],q[:,0]],order=1,mode='constant',cval=-1e8)>=-1.)
 for k in range(NF):
  m=M[k]>0;sd=distance_transform_edt(m)-distance_transform_edt(~m);ii=np.flatnonzero(v);jj=np.flatnonzero(c);v[ii]&=qualify(G,ii,sd,k);c[jj]&=qualify(cloud,jj,sd,k)
  if k%32==0:print(k,int(v.sum()),int(c.sum()),flush=True)
 assert v.any()
 V=v.reshape(tuple(DM));ls=np.flatnonzero(V.any(axis=(0,2)));top,bottom=ax[1][ls[-1]]+.5*s,ax[1][ls[0]]-.5*s;ys=np.linspace(top,bottom,30);yy=(ys[:-1]+ys[1:])*.5;assert top>bottom
 t_hull=time.monotonic()-start;np.savez_compressed(D0/'observed-volume-private.npz',inside=V,axes0=ax[0],axes1=ax[1],axes2=ax[2],cloud_consistent=c)
 # Convex support of actual feasible voxel cells at each selected y.
 theta=2*np.pi*np.arange(64)/64;dirs=np.c_[np.cos(theta),np.sin(theta)]
 def section(idx):
  x,z=np.where(V[:,idx,:]);p=np.c_[ax[0][x],ax[2][z]];assert len(p)>0;ctr=p.mean(0);corners=np.vstack([p+np.array([a,b])*.5*s for a in(-1,1)for b in(-1,1)]);h=(corners-ctr)@dirs.T
  area=ConvexHull(corners).volume
  return p,ctr,h.max(0),float(len(p)*s*s/area),float(area)
 raw=[];cells=[];raww=[];diag=[]
 for y in yy:
  i=int(ls[np.argmin(abs(ax[1][ls]-y))]);p,ctr,h,fill,area=section(i);raw.append(ctr);cells.append(h);raww.append(i);m=abs(cloud[:,1]-y)<=abs(yy[1]-yy[0])*.5
  diag.append({'observed_layer_offset_mm':float(abs(y-ax[1][i])*1000),'feasible_cell_centres':len(p),'occupied_cell_to_convex_area':fill,'convex_area_mm2':area*1e6,'near_section_original_cloud_count':int(m.sum()),'near_section_consistent_cloud_count':int((m&c).sum())})
 raw=np.array(raw);cells=np.array(cells);cent=gaussian_filter1d(raw,.65,axis=0,mode='nearest');fallback=0
 for j in range(29):
  if np.any(dirs@(cent[j]-raw[j])>=cells[j]-1e-8):cent[j]=raw[j];fallback+=1
 # Exact same frame orientation for both, no target geometry. Even support SPD ellipse.
 ra=[];rb=[];frames=[];prev=np.array([1.,0.])
 for j in range(29):
  h=cells[j]-dirs@(cent[j]-raw[j]);assert h.min()>0
  he=(h+np.roll(h,32))*.5;Dq=np.c_[dirs[:,0]**2,2*dirs[:,0]*dirs[:,1],dirs[:,1]**2];q=np.linalg.lstsq(Dq,he**2,rcond=None)[0];Q=np.array([[q[0],q[1]],[q[1],q[2]]]);eig,U=np.linalg.eigh(Q);eig=np.maximum(eig,(.00125)**2);Q=(U*eig)@U.T;major=U[:,1]
  if eig[1]/eig[0]<1.10:major=prev
  elif major@prev<0:major=-major
  prev=major;minor=np.array([-major[1],major[0]]);a=2*np.pi*np.arange(10)/10;rd=np.cos(a)[:,None]*major+np.sin(a)[:,None]*minor;frames.append(rd)
  ra.append(1/np.sqrt(np.einsum('ni,ij,nj->n',rd,np.linalg.inv(Q),rd)))
  d=rd@dirs.T;rb.append(np.min(np.divide(h[None,:],d,out=np.full_like(d,np.inf),where=d>1e-10),axis=1))
 frames=np.array(frames);ra=np.array(ra);rb=np.array(rb);assert np.isfinite(ra).all() and np.isfinite(rb).all() and min(ra.min(),rb.min())>0
 ra0=gaussian_filter1d(ra,.65,axis=0,mode='nearest');rb0=np.minimum(gaussian_filter1d(rb,.65,axis=0,mode='nearest'),rb)
 root=section(ls[-1])[1];tip=section(ls[0])[1]
 def make(k,r):
  X=cent[:,None]+frames*r[:,:,None];P=np.stack([X[:,:,0],np.broadcast_to(yy[:,None],(29,10)),X[:,:,1]],axis=-1).reshape(-1,3);P=np.vstack([P,[root[0],top,root[1]],[tip[0],bottom,tip[1]]]);F=[]
  for i in range(28):
   for j in range(10):
    a=i*10+j;b=i*10+(j+1)%10;c=a+10;d=b+10;F.extend([[a,b,c],[b,d,c]])
  for j in range(10):F.extend([[290,(j+1)%10,j],[291,280+j,280+(j+1)%10]])
  F=np.array(F,int);vol=np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6
  if vol<0:F=F[:,[0,2,1]]
  uv=np.vstack([np.c_[np.tile(np.arange(10)/10,29),np.repeat(np.arange(29)/28,10)],[[.5,0],[.5,1]]]);assert P.shape==(292,3) and F.shape==(580,3)
  # observed section support fit (not shape truth)
  vals=[];overs=[]
  for i in range(29):
   h=(X[i]-raw[i])@dirs.T;err=h.max(0)-cells[i];vals.extend(abs(err)*1000);overs.extend(np.maximum(err,0)*1000)
  np.savez_compressed(D0/(k+'-geometry-private.npz'),P=P,F=F,UV=uv)
  return {'geometry_sha':sha(D0/(k+'-geometry-private.npz')),'support_mean_abs_mm':float(np.mean(vals)),'support_max_over_mm':float(max(overs)),'support_mean_over_mm':float(np.mean(overs)),'ring_min_radius_mm':float(r.min()*1000)}
 t=time.monotonic();ar=make('A',ra0);ar['shape_seconds']=time.monotonic()-t;t=time.monotonic();br=make('B',rb0);br['shape_seconds']=time.monotonic()-t
 out={'scope':'Actual source-observed outer silhouette feasibility envelope and prior section surfaces; no true source P/I, hidden depth or held data. Both same 580T and centers/axes, A ellipse support prior B convex directional radial envelope. No exact rail claims.','actual_training_mask_sha':sha(E/'fit-input/work/masks.npy'),'actual_estimated_cloud_sha':sha(E/'fit-input/work/hair.npz'),'actual_train_views':192,'observed_grid_dims':DM.tolist(),'observed_feasible_cells':int(v.sum()),'observed_volume_sha':sha(D0/'observed-volume-private.npz'),'original_estimated_cloud_points':len(cloud),'cloud_points_all_cones_consistent':int(c.sum()),'cloud_consistent_fraction':float(c.mean()),'hull_seconds':t_hull,'observed_vertical_span_mm':float((top-bottom)*1000),'common_ring_count':29,'same_observed_section_mean_convex_fill':float(np.mean([q['occupied_cell_to_convex_area']for q in diag])),'min_convex_fill':float(min(q['occupied_cell_to_convex_area']for q in diag)),'maximum_nearest_layer_offset_mm':float(max(q['observed_layer_offset_mm']for q in diag)),'centroid_fallbacks':fallback,'section_observations':diag,'A':ar,'B':br,'seconds_total':time.monotonic()-start}
 save(D0/'fit-receipt-private.json',out);print({k:v for k,v in out.items()if k!='section_observations'},flush=True)
if __name__=='__main__':main()
