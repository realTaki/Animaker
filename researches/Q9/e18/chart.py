"""Independent chart and baseline frozen prior B only, actual native rim/source evaluated later."""
import sys,json,time,hashlib,importlib.util
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);E17=Path(sys.argv[2]);RT=Path(sys.argv[3]);R=Path(sys.argv[4]);sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
s=importlib.util.spec_from_file_location('rt',RT/'retopo.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def distance(Q,poly):
 a=poly;b=np.roll(poly,-1,axis=0);e=b-a;z=Q[:,None,:]-a;u=np.clip(np.einsum('nki,ki->nk',z,e)/np.sum(e*e,axis=1),0,1);return np.sqrt(np.min(np.sum((z-u[:,:,None]*e)**2,axis=2),axis=1))
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def ray(Q,P,F):
 t=P[F];xy=t[:,:,:2];a=xy[:,0];e=xy[:,1]-a;f=xy[:,2]-a;d=e[:,0]*f[:,1]-e[:,1]*f[:,0];use=np.flatnonzero(d>1e-11);a=a[use];e=e[use];f=f[use];d=d[use];out=[]
 for q in Q:
  w=q-a;u=(w[:,0]*f[:,1]-w[:,1]*f[:,0])/d;v=(e[:,0]*w[:,1]-e[:,1]*w[:,0])/d;z=1-u-v;ix=np.flatnonzero((u>=-1e-8)&(v>=-1e-8)&(z>=-1e-8))
  if not len(ix):out.append((None,None,None));continue
  ww=np.c_[z[ix],u[ix],v[ix]];height=np.sum(t[use[ix],:,2]*ww,axis=1);j=height.argmax();out.append((float(height[j]),use[ix[j]],ww[j]))
 return out
def main():
 t=time.monotonic();ob=np.load(D/'observation/rim-rig.npz');rim=ob['rim_P'];W0=ob['rim_W'];poly=rim[:,:2];assert len(rim)==116 and sum(m.cross(a,b)for a,b in zip(poly,np.roll(poly,-1,axis=0)))>0
 # Deterministic independent inside grid; no actual source interior vertex coordinates.
 ll=poly.min(0);hh=poly.max(0);grid=np.array([(x,y)for y in np.arange(ll[1]+.0015,hh[1],.003)for x in np.arange(ll[0]+.0015,hh[0],.003)if m.inside((x,y),poly)]);di=distance(grid,poly);grid=grid[di>=.0015];v=np.min(np.sum((grid[:,None,:]-poly[None,:,:])**2,axis=2),axis=1);chosen=[]
 for i in range(192):
  j=int(np.argmax(v));assert v[j]>0;chosen.append(grid[j]);v=np.minimum(v,np.sum((grid-grid[j])**2,axis=1));v[j]=-1
 X=np.vstack([poly,np.array(chosen)]);F=m.ear(np.arange(116),X)
 for j in range(116,len(X)):F=m.insert(F,X,j)
 bd=set(tuple(sorted((i,(i+1)%116)))for i in range(116));F,flips,pas=m.fair(F,X,bd);F=np.asarray(F,int);assert F.shape==(498,3) and len(X)==308 and np.array_equal(m.boundary(F),np.arange(116))
 area=np.cross(np.c_[X[F[:,1]]-X[F[:,0]],np.zeros(len(F))],np.c_[X[F[:,2]]-X[F[:,0]],np.zeros(len(F))])[:,2];assert area.min()>1e-11
 projected_area=float(area.sum()/2);polygon_area=sum(m.cross(a,b)for a,b in zip(poly,np.roll(poly,-1,axis=0)))/2;assert abs(projected_area-polygon_area)<1e-10
 chsec=time.monotonic()-t;t=time.monotonic()
 # Frozen published prior geometry actually decoded from its ordinary GLB, not hidden native source.
 g=PosedGLB(E17/'B.glb');assert sha(E17/'B.glb')=='b7e2c63298dd520a9cb543b54de2ca62c9f4825f96a1b5d2b57769d5c91f62f6';p=g.doc['meshes'][0]['primitives'][0];A=p['attributes'];P=g.array(A['POSITION']).astype(float);T=g.array(p['indices']).reshape(-1,3).astype(int);J=g.array(A['JOINTS_0']).astype(int);w=g.array(A['WEIGHTS_0']);W=np.zeros((len(P),60))
 for k in range(4):np.add.at(W,(np.arange(len(P)),J[:,k]),w[:,k])
 z=ray(X,P,T);assert all(k[0] is not None for k in z);height=np.array([a[0]for a in z]);weights=np.array([a[2]@W[T[a[1]]]for a in z])
 di=distance(X,poly);q=np.sum((X[:,None,:]-poly[None,:,:])**2,axis=2);ix=np.argsort(q,axis=1,kind='stable')[:,:4];coef=1/np.maximum(np.take_along_axis(q,ix,axis=1),1e-14);coef/=coef.sum(1,keepdims=True);dr=rim[:,2]-height[:116];fade=1-smooth(di/.018)
 height+=fade*np.einsum('ij,ij->i',coef,dr[ix]);W=weights*(1-fade[:,None])+fade[:,None]*np.einsum('ij,ijk->ik',coef,W0[ix]);jj=np.argsort(-W,axis=1,kind='stable')[:,:4];WW=np.zeros_like(W);np.put_along_axis(WW,jj,np.take_along_axis(W,jj,axis=1),axis=1);WW/=WW.sum(1,keepdims=True)
 P0=np.c_[X,height];P0[:116]=rim;WW[:116]=W0;np.savez_compressed(D/'A-geometry.npz',P=P0-ob['origin'],F=F,W=WW,cuff=np.arange(116),chart=X,boundary_distance=di)
 rec={'A_native_prior_sha':sha(E17/'B.glb'),'actual_B_ray_support':len(X),'chart_V':len(X),'chart_T':len(F),'rim':116,'interior':192,'chart_projection_min_double_area_mm2':float(area.min()*1e6),'chart_area_error_m2':abs(projected_area-polygon_area),'fair_edge_flips':flips,'fair_passes':pas,'chart_seconds':chsec,'A_initializer_seconds':time.monotonic()-t,'A_geometry_sha':sha(D/'A-geometry.npz')}
 (D/'A-initialization-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec,flush=True)
if __name__=='__main__':main()
