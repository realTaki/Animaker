"""Independent chart+common observations. No evaluator/source-private path is referenced by this fitter."""
import sys,json,time,hashlib,importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
import render
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);RT=Path(sys.argv[2]);sp=importlib.util.spec_from_file_location('rt',RT/'retopo.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def distance(Q,poly):
 a=poly;b=np.roll(poly,-1,axis=0);e=b-a;z=Q[:,None,:]-a;u=np.clip(np.einsum('nki,ki->nk',z,e)/np.sum(e*e,axis=1),0,1);return np.sqrt(np.min(np.sum((z-u[:,:,None]*e)**2,axis=2),axis=1))
def bary_rows(pts,X,F):
 t=X[F];a=t[:,0];e=t[:,1]-a;f=t[:,2]-a;det=e[:,0]*f[:,1]-e[:,1]*f[:,0];assert np.all(det>1e-11)
 rows=[];ids=[]
 for i,q in enumerate(pts):
  d=q-a;b=(d[:,0]*f[:,1]-d[:,1]*f[:,0])/det;c=(e[:,0]*d[:,1]-e[:,1]*d[:,0])/det;g=np.flatnonzero((b>=-1e-9)&(c>=-1e-9)&(b+c<=1+1e-9))
  if len(g):
   k=g[0];r=np.zeros(len(X));r[F[k]]=[1-b[k]-c[k],b[k],c[k]];rows.append(r);ids.append(i)
 return np.array(rows),np.array(ids,int)
def residual(G,Y,z):return float(np.sqrt(np.mean((G@z-Y)**2))*1000)
def main():
 t=time.monotonic();obs=D/'observation';cfg=json.load(open(obs/'packet.json'));ob=np.load(obs/'rim-rig.npz');R=(ob['rim_P']-ob['origin'])@ob['chart_basis'];W0=ob['rim_W'];n=len(R);assert n==57;poly=R[:,:2];area=sum(m.cross(a,b)for a,b in zip(poly,np.roll(poly,-1,axis=0)))/2;assert area>0
 assert all(not m.intersects(poly[i],poly[(i+1)%n],poly[j],poly[(j+1)%n])for i in range(n)for j in range(i+2,n)if (j+1)%n!=i),'not a simple projected boundary'
 ll=poly.min(0);hh=poly.max(0);grid=np.array([(x,y)for y in np.arange(ll[1]+.0015,hh[1],.003)for x in np.arange(ll[0]+.0015,hh[0],.003)if m.inside((x,y),poly)]);grid=grid[distance(grid,poly)>=.0015];v=np.min(np.sum((grid[:,None,:]-poly[None,:,:])**2,axis=2),axis=1);chosen=[]
 for _ in range(68):
  j=int(np.argmax(v));assert v[j]>0;chosen.append(grid[j]);v=np.minimum(v,np.sum((grid-grid[j])**2,axis=1));v[j]=-1
 X=np.vstack([poly,np.array(chosen)]);T=m.ear(np.arange(n),X)
 for j in range(n,len(X)):T=m.insert(T,X,j)
 bd=set(tuple(sorted((i,(i+1)%n)))for i in range(n));T,flips,pas=m.fair(T,X,bd);F=np.asarray(T,int);assert F.shape==(191,3) and np.array_equal(m.boundary(F),np.arange(n));da=np.cross(np.c_[X[F[:,1]]-X[F[:,0]],np.zeros(len(F))],np.c_[X[F[:,2]]-X[F[:,0]],np.zeros(len(F))])[:,2];assert da.min()>1e-11 and abs(da.sum()/2-area)<1e-10
 # Common positive uniform graph harmonic skin, top4 normalized. Boundary original W unchanged.
 E=m.edges(F);adj=[set()for _ in X]
 for i,j in E:adj[i].add(j);adj[j].add(i)
 L=np.eye(len(X))
 for i,a in enumerate(adj):L[i,sorted(a)]=-1/len(a)
 Wi=np.linalg.solve(L[n:,n:],-L[n:,:n]@W0);assert Wi.min()>-1e-10;Wi=np.maximum(Wi,0);J=np.argsort(-Wi,axis=1,kind='stable')[:,:4];WW=np.zeros_like(Wi);np.put_along_axis(WW,J,np.take_along_axis(Wi,J,axis=1),axis=1);WW/=WW.sum(1,keepdims=True);W=np.vstack([W0,WW]);lost=1-np.take_along_axis(Wi,J,axis=1).sum(1);chsec=time.monotonic()-t
 # Position data shared exactly, choose deterministic evenly stratified raster row-major 2000 pixels/view.
 t=time.monotonic();G=[];Y=[];sample=[]
 for i,(yaw,pitch) in enumerate(cfg['train_views']):
  a=np.load(obs/f'visible-{i}.npz');yx=np.argwhere(a['mask']);assert len(yx)>=2000;yx=yx[np.linspace(0,len(yx)-1,2000,dtype=int)];y,x=yx.T;S=cfg['res'];s=cfg['span_m'];p=np.c_[((x+.5)-S/2)*s/S,-((y+.5)-S/2)*s/S,a['depth'][y,x]]@render.basis(yaw,pitch).T@ob['chart_basis'];g,ids=bary_rows(p[:,:2],X,F);assert len(ids)>=.92*len(p)
  G.append(g);Y.append(p[ids,2]);sample.append({'selected':len(yx),'in_chart':len(ids)})
 G=np.vstack(G);Y=np.concatenate(Y)
 # Standard equal mean position residual + .05 harmonic umbrella height residual in both arms. One linear solve per arm.
 H=np.vstack([G/np.sqrt(len(G)),np.sqrt(.05/len(X[n:]))*L[n:]])
 y=np.r_[Y/np.sqrt(len(G)),np.zeros(len(X[n:]))];rhs=y-H[:,:n]@R[:,2];M=H[:,n:];rank=np.linalg.matrix_rank(M);assert rank==len(X)-n
 np.savez_compressed(D/'shared-chart-private.npz',X=X,F=F,W=W,boundary=R,G=G,Y=Y,L=L)
 shared={'chart_T':len(F),'chart_V':len(X),'rim':n,'chart_min_double_area_mm2':float(1e6*da.min()),'chart_area_mismatch_m2':float(abs(da.sum()/2-area)),'chart_edge_flips':flips,'chart_passes':pas,'chart_seconds':chsec,'common_observation_seconds':time.monotonic()-t,'samples':sample,'rank':int(rank),'max_weight_truncation':float(lost.max()),'shared_chart_sha':sha(D/'shared-chart-private.npz')}
 save(D/'shared-chart-receipt.json',shared)
 t=time.monotonic();az=np.linalg.lstsq(M,rhs,rcond=None)[0];sa=time.monotonic()-t
 def geom(k,z):
  zz=np.r_[R[:,2],z];P=np.c_[X,zz]@ob['chart_basis'].T;P[:n]=ob['rim_P']-ob['origin'];np.savez_compressed(D/(k+'-geometry.npz'),P=P,F=F,W=W,cuff=np.arange(n),chart_X=X,chart_Z=zz)
  return zz
 za=geom('A',az)
 R0={'A_geometry_sha':sha(D/'A-geometry.npz'),'shared_chart_receipt_sha':sha(D/'shared-chart-receipt.json'),'position_RMS_mm':residual(G,Y,za),'seconds':sa};save(D/'A-fit-receipt.json',R0)
 # C-only data: native-visible adjacent exterior tangent plane, anchored at exact edge midpoint. No exterior plane used for A.
 a=np.load(obs/'exterior-tangent.npz');Q=[];V=[];used=[];bad=0
 for k,(i,j) in enumerate(a['edge']):
  if not a['qualified'][k]:continue
  fidx,_,_=E[tuple(sorted((i,j)))][0];h,=[z for z in F[fidx]if z not in(i,j)]
  if h<n:bad+=1;continue
  # Actual plane signed distance divided by its local chart z to give an honest depth target, all n_z qualified >=.25.
  nrm=a['normal_local'][k];mid=(R[i]+R[j])/2;tar=mid[2]-nrm[:2]@(X[h]-mid[:2])/nrm[2];rr=np.zeros(len(X));rr[h]=1;Q.append(rr);V.append(tar);used.append(k)
 assert len(Q)>=24
 Q=np.array(Q);V=np.array(V);g=np.sqrt(.20/len(Q));K=np.vstack([M,g*Q[:,n:]]);v=np.r_[rhs,g*(V-Q[:,:n]@R[:,2])]
 t=time.monotonic();rr=lsq_linear(K,v,bounds=(az-.006,az+.006),method='bvls',tol=1e-11,max_iter=200);sc=time.monotonic()-t;assert rr.success and np.isfinite(rr.x).all()
 zc=geom('C',rr.x)
 assert np.array_equal(np.load(D/'A-geometry.npz')['P'][:n],np.load(D/'C-geometry.npz')['P'][:n])
 rec={'A':R0,'C_geometry_sha':sha(D/'C-geometry.npz'),'C_seconds':sc,'extra_source_visible_tangent_planes_used':len(Q),'distinct_interior_first_ring_vertices':int(np.unique(np.argmax(Q,axis=1)).size),'qualified_boundary_only_faces_abstained':bad,'max_depth_change_mm':float(abs(za-zc).max()*1000),'tangent_fit_A_RMS_mm':residual(Q,V,za),'tangent_fit_C_RMS_mm':residual(Q,V,zc),'C_position_RMS_mm':residual(G,Y,zc),'C_solver_status':int(rr.status),'C_solver_iterations':int(rr.nit),'C_active_bounds':int((rr.active_mask!=0).sum())}
 save(D/'C-fit-receipt.json',rec);print(shared,rec,flush=True)
if __name__=='__main__':main()
