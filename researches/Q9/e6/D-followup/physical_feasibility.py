"""Source-independent actual native predictive guard, no authored targets or saved D keys."""
import sys,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;ROOT=D.parent
from gap_control import solve_bound,active_states,axis_for,MARGIN,BOUND
from geometry import bind_rest,frame
def feasibility(canon):
 z,ids,n,s,m,ix,C,poses,lo,hi,rows=solve_bound(canon)
 from strict_crossing_gate import exact,cross_exact
 if lo>hi:return {'qualified':False,'reason':'linear separation infeasible'}
 k=np.ceil((lo+.001)/.001)*.001
 assert k<=hi and k<=BOUND
 q=s[:,None]*n;DG=C.copy();DG[1]+=k*q;G=z['G']*1000;F=z['GF'];r=z['region'];assert np.array_equal(DG[:,z['rim']],C[:,z['rim']]);assert np.array_equal(DG[:,np.setdiff1d(np.arange(len(G)),r)],C[:,np.setdiff1d(np.arange(len(G)),r)])
 bind_i,bb,off,_=bind_rest(z['P'],z['F'],z['G']);bm=np.load(ROOT/'private/B-raw-map.npz')['body_raw'];_,first=np.unique(bm,return_index=True)
 affected=F[z['faces']];edge=z['edges'][np.isin(z['edges'],r).any(1)]
 stats=[];bad_new=[];active_margin=[];area_min=[];edge_min=[];edge_max=[];gap_min=[]
 # All old33 states, actual fixed native skin transforms and current C.
 # Prior source-neutral and C pair sets allowable; candidate adds no other IDs.
 for v,p in active_states():
  U=poses[p];R,T=U['R'],U['t'];pose=lambda Q:np.einsum('vab,vb->va',R,Q)+T
  neutral=pose(G);cp=pose(G+v[0]*C[0]+v[1]*C[1]);dp=pose(G+v[0]*DG[0]+v[1]*DG[1])
  assert np.array_equal(dp,cp)if v[1]==0 else True
  A,B=cp[ids];axis,sn=axis_for(A,B);DA,DB=dp[ids];axis2,sn2=axis_for(DA,DB)
  gap0=float(np.min(DB@axis)-np.max(DA@axis));gap2=float(np.min(DB@axis2)-np.max(DA@axis2))
  if v[1]>0:active_margin.append(min(gap0,gap2))
  fn=neutral[affected];fa=dp[affected];normal=np.cross(fn[:,1]-fn[:,0],fn[:,2]-fn[:,0]);den=(normal*normal).sum(1);good=den>=.02**2
  ca=np.cross(fa[:,1]-fa[:,0],fa[:,2]-fa[:,0]);ar=((ca*normal).sum(1)/np.maximum(den,1e-30))[good]
  el=np.linalg.norm(neutral[edge[:,1]]-neutral[edge[:,0]],axis=1);e=np.linalg.norm(dp[edge[:,1]]-dp[edge[:,0]],axis=1)/np.maximum(el,1e-12);e=e[el>=.1]
  # actual source body morph is legitimate input in historical poses.
  from geometry import frame
  bp=next(o.points for o in m.parts(morphs=dict(zip(['Chest_L','Spine_L'],v)),clip=U['clip'],time=U['time'])if o.name=='body/0')[first]*1000
  tri=bp[z['F'][bind_i[r]]];anchor=np.einsum('ni,nij->nj',bb[r],tri);out=frame(tri)[:,:,2];bg=((dp[r]-anchor)*out).sum(1)
  # Compare full original actual strict self against known C and neutral-pose body.
  # No actual source author target used; diagnostics only. This is a sufficient but not necessary guard.
  oldn=exact(neutral/1000,F,np.ones(len(F),bool));oldc=exact(cp/1000,F,np.ones(len(F),bool));new=exact(dp/1000,F,np.ones(len(F),bool));added=sorted(set(map(tuple,new))-set(map(tuple,oldn))-set(map(tuple,oldc)))
  if added:bad_new.append({'shape':v,'pose':p,'pairs':[list(map(int,x))for x in added]})
  area_min.append(float(ar.min()));edge_min.append(float(e.min()));edge_max.append(float(e.max()));gap_min.append(float(bg.min()))
  stats.append({'weights':list(v),'pose':p,'frozen_axis_gap_mm':gap0,'dynamic_edge_axis_gap_mm':gap2,'neutral_ratio_min':float(ar.min()),'edge_ratio_minmax':[float(e.min()),float(e.max())],'gap_min_mm':float(bg.min()),'neutral_self':len(oldn),'C_self':len(oldc),'predictive_self':len(new),'added_vs_C_or_neutral':len(added)})
  print(v,p,'sep',round(gap0,6),round(gap2,6),'area',round(ar.min(),5),'extra',len(added),flush=True)
 relative_B=np.max(np.linalg.norm(DG-z['B']*1000,axis=2));res={'historical_only':True,'candidate_not_saved':True,'amplitude_mm':float(k),'max_increment_mm':float(np.linalg.norm(DG-C,axis=2).max()),'max_total_change_from_B_mm':float(relative_B),'active_gap_min_mm':float(min(active_margin)),'neutral_area_ratio_min':float(min(area_min)),'edge_ratio_min':float(min(edge_min)),'edge_ratio_max':float(max(edge_max)),'body_anchor_gap_min_mm':float(min(gap_min)),'new_pair_against_C_and_neutral':bad_new,'historical_rows':stats}
 # Original C pose-neutral geometry guards retained with machine precision tolerance.
 res['gates']={'bounded':k<=BOUND and relative_B<=5,'positive_active_full_faces':min(active_margin)>=MARGIN-1e-9,'area':min(area_min)>=.40-1e-6,'edge':min(edge_min)>=.45-1e-6 and max(edge_max)<=1.80+1e-6,'body_anchor_gap':min(gap_min)>=.5-1e-6,'no_new_vs_C_or_neutral':not bad_new}
 res['gates']={k:bool(v)for k,v in res['gates'].items()};res['qualified']=all(res['gates'].values());return res
if __name__=='__main__':
 p=feasibility(Path(sys.argv[1]));(D/'physical-feasibility.json').write_text(json.dumps(p,indent=2)+'\n');print({k:v for k,v in p.items()if k!='historical_rows'},flush=True)
