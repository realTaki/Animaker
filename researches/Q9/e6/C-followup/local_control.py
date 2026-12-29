"""Local support selection for the prior observed actual navel failure. No author target keys."""
import os,sys,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
D=Path(__file__).resolve().parent;ROOT=D.parent
sys.path.insert(0,str(ROOT))
from geometry import bind_rest,boundary
def prepare(canon):
 sys.path.insert(0,str(canon/'base/qa'))
 from strict_crossing_gate import exact
 a=np.load(ROOT/'private/fit-input.npz');assert 'garment_keys'not in a
 P,F,G,GF=a['body_P'],a['body_F'],a['garment_P'],a['garment_F']
 B=np.load(ROOT/'private/B-keys.npz')['keys']
 diag=json.loads((ROOT/'failure-diagnosis.json').read_text());bad={209}
 for row in diag['rows']:
  for k in ('A','B'):
   if k in row:
    z=row[k];bad.update(n for t in z['new_self_pair_IDs']for n in t)
    if z['area_ratio']<.25:bad.add(z['worst_facet_ID'])
 # Native originally self-intersecting crease witnesses included entirely in affine core, not erased.
 old=exact(G,GF,np.ones(len(GF),bool));bad.update(old.ravel().tolist())
 seeds=np.unique(GF[sorted(bad)]);e=np.concatenate([GF[:,[0,1]],GF[:,[1,2]],GF[:,[2,0]]]);e=np.unique(np.sort(e,axis=1),axis=0);x,y=np.concatenate((e,e[:,::-1])).T
 graph=coo_matrix((np.ones(len(x)),(x,y)),shape=(len(G),len(G))).tocsr()
 dist=dijkstra(graph,directed=False,indices=seeds,unweighted=True,min_only=True)
 # One-ring core, three smooth graph rings, zero at d=4.
 t=np.clip((dist-1)/3,0,1);w=1-3*t*t+2*t*t*t;w[~np.isfinite(dist)]=0
 rim,_=boundary(GF);assert np.max(w[rim])==0
 region=np.flatnonzero(w>0);core=np.flatnonzero(w==1);faces=np.flatnonzero(np.isin(GF,region).any(1));assert len(region)
 i,b,o,d=bind_rest(P,F,G);q=np.einsum('ni,nij->nj',b,P[F[i]])
 # Actual native body support within 12 mm of one of the local core bind points.
 # Spatial distance only from known rest geometry; no authored cloth targets.
 dist0=cKDTree(q[core]).query(P)[0];keep=dist0<=.012
 support=np.flatnonzero(keep);cent=q[core].mean(0);scale=.025
 X=np.c_[np.ones(len(support)),(P[support]-cent)/scale];Y=a['body_keys'][:,support].transpose(0,1,2)
 wt=np.exp(-.5*(dist0[support]/.008)**2);XG=np.c_[np.ones(len(G)),(G-cent)/scale]
 cond=np.linalg.svd(X*np.sqrt(wt[:,None]),compute_uv=False)
 return {'a':a,'P':P,'F':F,'G':G,'GF':GF,'B':B,'bad':np.array(sorted(bad)),'seed':seeds,'region':region,'core':core,'faces':faces,'w':w,'rim':rim,'q':q,'support':support,'cent':cent,'X':X,'XG':XG,'Y':Y,'wt':wt,'cond':cond,'edges':e}
def summary(z):
 return {'historical_failure_seed_faces':len(z['bad']),'original_seed_vertices':len(z['seed']),'affine_core_vertices':len(z['core']),'local_editable_vertices':len(z['region']),'actual_affected_faces':len(z['faces']),'protected_opening_rows':len(z['rim']),'body_support_vertices':len(z['support']),'spatial_design_singular_values':z['cond'].tolist(),'design_cond':float(z['cond'][0]/z['cond'][-1]),'core_bbox_mm':(np.stack([z['G'][z['core']].min(0),z['G'][z['core']].max(0)])*1000).tolist(),'region_bbox_mm':(np.stack([z['G'][z['region']].min(0),z['G'][z['region']].max(0)])*1000).tolist()}
if __name__=='__main__':
 z=prepare(Path(sys.argv[1]));s=summary(z);(D/'support-qualification.json').write_text(json.dumps(s,indent=2)+'\n');print(s)
