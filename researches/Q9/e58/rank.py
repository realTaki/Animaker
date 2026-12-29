"""Geometry-only priority: choose exactly same count for two actual native face-distance measures. No strict predicate imported."""
from common import *

def dot(x,y):return np.einsum('...i,...i->...',x,y)
def point_tri2(p,t):
 # p[N,3,3]: three sample points per pair, t[N,3,3]: opposite triangle.
 a,b,c=[t[:,i,None,:] for i in range(3)];u=b-a;v=c-a;x=p-a
 uu=dot(u,u);uv=dot(u,v);vv=dot(v,v);xu=dot(x,u);xv=dot(x,v)
 n=np.cross(u,v);det=dot(n,n);ok=det>0
 bu=np.divide(vv*xu-uv*xv,det,out=np.zeros_like(xu),where=ok);bv=np.divide(uu*xv-uv*xu,det,out=np.zeros_like(xv),where=ok)
 inside=ok&(bu>=0)&(bv>=0)&(bu+bv<=1)
 plane=np.divide(dot(x,n)**2,det,out=np.full_like(xu,np.inf),where=ok)
 ds=[]
 for s,e in ((a,b),(b,c),(c,a)):
  ed=e-s;pt=p-s;ed2=dot(ed,ed);w=np.clip(np.divide(dot(pt,ed),ed2,out=np.zeros(p.shape[:2]),where=ed2>0),0,1);q=pt-ed*w[...,None];ds.append(dot(q,q))
 return np.where(inside,plane,np.minimum.reduce(ds))

def score(tri,which):
 A,B=tri[:,0],tri[:,1]
 if which=='A':
  ab=A[:,:,None,:]-B[:,None,:,:];return np.einsum('...i,...i->...',ab,ab).min(axis=(1,2))
 assert which=='B';return np.minimum(point_tri2(A,B).min(1),point_tri2(B,A).min(1))

def priority(P,F,pairs,which):
 T=P[F[pairs]];d=score(T,which);assert d.shape==(len(pairs),) and np.all(np.isfinite(d)) and np.min(d)>=0.
 order=np.lexsort((pairs[:,1],pairs[:,0],d));return order[:BUDGET],d

def scalar_point_tri2(p,v):
 # Independent scalar implementation: explicit segment distance, solve point projection on triangle using lstsq.
 a,b,c=v;ed=np.column_stack([b-a,c-a]);r,_,rank,_=np.linalg.lstsq(ed,p-a,rcond=0)
 d=[]
 if rank==2 and np.min(r)>=0 and r.sum()<=1:d.append(np.sum((p-a-ed@r)**2))
 for s,e in ((a,b),(b,c),(c,a)):
  u=e-s;z=u@u;t=np.clip((p-s)@u/z,0.,1.) if z>0 else 0.;d.append(np.sum((p-s-t*u)**2))
 return min(d)

def main():
 assert not (D/'rank-receipt.json').exists() and not (D/'private/rank-output.npz').exists()
 q=json.loads((D/'qualification.json').read_text());assert q['qualified'] and not q['held_strict_labels_read'] and not q['rank_computed'];assert sha(D/'private/source-input.npz')==q['private_source_input_sha256'];d=np.load(D/'private/source-input.npz');F=d['F'];owner=d['owner'];assert digest(F)==q['exact_original_face_sha256']
 # Development-only numerical check on actual original rest query points/triangles, not strict labels or synthetic mesh.
 rest=d['P_rest'];j=np.flatnonzero(owner==1);ix=np.linspace(0,len(j)-1,64,dtype=int);A=rest[F[j[ix]]];B=rest[F[j[(ix+71)%len(j)]]];s1=point_tri2(A,B);s2=np.array([[scalar_point_tri2(p,b) for p in a]for a,b in zip(A,B)]);err=float(np.max(abs(s1-s2)));assert err<=1e-12 and np.allclose(s1,s2,rtol=1e-9,atol=1e-13)
 rows=[];out={}
 for x in q['blocks']:
  state,k=x['pose'],x['owner'];P=d['P_'+state];pairs=d[f'b_{state}_{k}'];assert digest(pairs)==x['broadphase_sha256'] and digest(P)==q['exact_pose_geometry_hashes'][state]
  ix={};rt={}
  for arm in 'AB':
   (sel,ds),tm=timed(lambda:priority(P,F,pairs,arm));assert len(sel)==len(np.unique(sel))==BUDGET
   ix[arm]=sel;out[f'{state}_{k}_{arm}']=sel;out[f'{state}_{k}_{arm}_score']=ds
   rt[arm]={'rank_cpu_wall':tm,'score_sha256':digest(ds),'selected_index_sha256':digest(sel),'selected_pair_sha256':digest(pairs[sel]),'selected_max_distance_mm':float(np.sqrt(ds[sel].max())*1000),'selected_zero_distance_count':int((ds[sel]==0).sum())}
  assert np.all(out[f'{state}_{k}_B_score']<=out[f'{state}_{k}_A_score']+1e-15)
  row={'pose':state,'owner':k,'candidate_pairs':len(pairs),'budget_each':BUDGET,'shared_selected_pairs':len(np.intersect1d(ix['A'],ix['B'])),'methods':rt};rows.append(row);print(row,flush=True)
 np.savez_compressed(D/'private/rank-output.npz',**out)
 dump(D/'rank-receipt.json',{'scope':'All six actual native geometry-only priority ranks frozen; no held strict labels read or computed','qualification_sha256':sha(D/'qualification.json'),'source_input_sha256':sha(D/'private/source-input.npz'),'rank_code_sha256':sha(Path(__file__)),'actual_source_point_triangle_numeric_check':{'actual_development_pairs':64,'actual_sample_points':192,'max_abs_distance_squared_m2_disagreement':err},'rank_npz_sha256':sha(D/'private/rank-output.npz'),'held_labels_read':False,'blocks':rows})
if __name__=='__main__':main()
