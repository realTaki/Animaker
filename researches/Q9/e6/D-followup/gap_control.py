"""Deterministic two-side separation basis in actual C local support, no author garment keys."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
D=Path(__file__).resolve().parent;ROOT=D.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'C-followup'))
from local_control import prepare
from pair_diagnostics import PAIR,sep,signed_gap
MARGIN=.01 # mm, 200x prior actual stock/CPU readback difference
BOUND=.15 # mm half-gap adjustment cap
def direction_basis(canon):
 z=prepare(canon);G=z['G']*1000;faces=z['GF'];r=z['region'];ids=faces[list(PAIR)];a,b=G[ids];gap,n=sep(a,b)
 assert gap>0
 # Exact rest direction from the single actual qualifying edge-cross axis (1→2, 2→0).
 x=-np.cross(a[2]-a[1],b[0]-b[2]);x/=np.linalg.norm(x);assert np.dot(x,n)>1-1e-9;n=x
 assert np.isin(ids,r).all() and len(np.unique(ids))==6
 e=z['edges'];len0=np.linalg.norm(G[e[:,0]]-G[e[:,1]],axis=1);w=1/np.maximum(len0,.1)
 i,j=np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]];adj=coo_matrix((np.r_[w,w],(i,j)),shape=(len(G),len(G))).tocsr();L=diags(np.asarray(adj.sum(1)).ravel())-adj
 s=np.zeros(len(G));s[ids[0]]=-1;s[ids[1]]=1;free=np.setdiff1d(r,ids.ravel())
 s[free]=spsolve(L[free][:,free],-(L[free]@s))
 assert np.abs(s).max()<=1+1e-10
 assert np.max(np.abs(s[z['rim']]))==0
 return z,ids,n,s
def pose_data(canon,z):
 sys.path.insert(0,str(canon/'base/qa'))
 from posed_glb import PosedGLB
 m=PosedGLB(ROOT/'C-followup/private/C.glb')
 raw=np.load(ROOT/'C-followup/private/C-raw-map.npz')['garment_raw'];_,ix=np.unique(raw,return_index=True)
 skin=m.doc['skins'][0];ib=m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
 J=z['a']['garment_J'].astype(int);W=z['a']['garment_W'].astype('f4').astype(float);W/=W.sum(1,keepdims=True)
 C=np.load(ROOT/'C-followup/private/C-keys.npz')['keys']*1000
 p={}
 for name,cl,t in [('rest',None,0.),('bend','Bend',1.),('side','Side',1.),('bendhalf','Bend',.5),('sidehalf','Side',.5)]:
  world=m.world(moved=m._at_time(cl,t) if cl else {});mat=np.array([world[n]for n in skin['joints']])@ib
  mm=np.einsum('vj,vjab->vab',W,mat[J]);R=mm[:,:3,:3];T=mm[:,:3,3]*1000
  p[name]={'R':R,'t':T,'clip':cl,'time':t}
 return m,ix,C,p
def active_states():
 # All actual pre-D historically observed shape/pose rosters. Zero or chest-only are inherited.
 old=[(0,0),(1,0),(0,1),(.5,0),(0,.5),(.35,.65),(.65,.35),(1,1)]
 newer=[(.2,.8),(.8,.2),(.8,.8)]
 return [(v,p)for v in old for p in ('rest','bend','side')]+[(v,p)for v in newer for p in ('rest','bendhalf','sidehalf')]
def axis_for(A,B):
 e=A[2]-A[1];f=B[0]-B[2];x=-np.cross(e,f);l=np.linalg.norm(x);sn=l/(np.linalg.norm(e)*np.linalg.norm(f));assert sn>.10
 return x/l,sn
def solve_bound(canon):
 z,ids,n,s=direction_basis(canon);m,ix,C,poses=pose_data(canon,z);G=z['G']*1000;q=s[:,None]*n;lo=0.;hi=BOUND;rows=[]
 for v,p in active_states():
  b=poses[p];pts=G+v[0]*C[0]+v[1]*C[1]
  actual=np.einsum('vab,vb->va',b['R'],pts)+b['t'];ref=next(o.points for o in m.parts(morphs=dict(zip(['Chest_L','Spine_L'],v)),clip=b['clip'],time=b['time'])if o.name=='garment/0')[ix]*1000
  assert np.max(np.abs(actual-ref))<.001
  A,B=actual[ids];n1,sn=axis_for(A,B);base=B@n1;off=A@n1
  X=np.einsum('vab,vb->va',b['R'],q)*v[1];xa,xb=X[ids];rate=(xb@n1)[:,None]-(xa@n1)[None,:];gap=base[:,None]-off[None,:]
  rr={'weights':list(v),'pose':p,'C_actual_gap_mm':float(gap.min()),'edge_axis_sine':float(sn),'min_slope':float(rate.min()),'active':v[1]>0}
  if v[1]>0:
   # Source-independent robust full-face separating plane inequalities for all 9 vertex comparisons,
   # fixed actual C feature axis per historical state. No target-derived direction.
   for j,k in zip(gap.ravel(),rate.ravel()):
    if k>1e-12:lo=max(lo,(MARGIN-j)/k)
    elif k<-1e-12:hi=min(hi,(MARGIN-j)/k)
    elif j<MARGIN:raise ValueError('Unresponsive active separation constraint')
  rows.append(rr)
 assert lo>=0
 return z,ids,n,s,m,ix,C,poses,lo,hi,rows
if __name__=='__main__':
 z,ids,n,s,m,ix,C,poses,lo,hi,rows=solve_bound(Path(sys.argv[1]));q={'source_independent_gap_rule':'Per-side harmonic scalar field ±1 at actual neutral-fold vertices, zero outside C local region, only Spine_L, source neutral consistent oriented edge-cross plane; all nine vertex differences per historical active shape/actual native pose at least .01mm, correction amplitude ≤.15mm','historical_state_count':len(rows),'active_count':sum(x['active']for x in rows),'source_neutral_rest_gap_mm':sep(z['G'][ids[0]]*1000,z['G'][ids[1]]*1000)[0],'basis_affected_vertices':int((np.abs(s)>1e-12).sum()),'protected_opening_vertices':len(z['rim']),'lower_mm':float(lo),'upper_mm':float(hi),'linear_feasible':bool(lo<=hi),'historical_rows':rows}
 (D/'linear-feasibility.json').write_text(json.dumps(q,indent=2)+'\n');print({k:v for k,v in q.items()if k!='historical_rows'})
