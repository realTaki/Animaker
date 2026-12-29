from scout import *
from scipy.optimize import minimize
def main():
 g=PosedGLB(SRC);ids={n.get('name'):i for i,n in enumerate(g.nodes)};arm=[ids[x]for x in ['upperarm_l','lowerarm_l','hand_l']];Q=[];ax=[];out=[];private={};owners=[]
 for ph in DEV:
    w=g.world(moved=g._at_time(CLIP,ph*g.clip_length(CLIP)));a,e,h=[w[k][:3,3]for k in arm];axis=unit(h-a);q=unit(e-a-axis*((e-a)@axis));R=w[g.parent[arm[0]]][:3,:3];ax.append(R.T@axis);Q.append(R.T@q)
 Q=np.asarray(Q);ax=np.asarray(ax)
 v=lambda t:np.array([np.sin(t[0])*np.cos(t[1]),np.sin(t[0])*np.sin(t[1]),np.cos(t[0])])
 def score(t):
    p=v(t);d=p-(ax@p)[:,None]*ax;norm=np.linalg.norm(d,axis=1)
    if norm.min()<1e-8:return 1e6
    angle=np.arccos(np.clip(np.einsum('ij,ij->i',d/norm[:,None],Q),-1,1));return np.mean(angle**2)
 # Fixed complete coarse spherical development grid and bounded refinements; no held.
 grid=[(score([a,b]),[a,b])for a in np.linspace(.05,np.pi-.05,31)for b in np.linspace(-np.pi,np.pi,61,endpoint=False)];z=min(grid,key=lambda x:x[0]);r=minimize(score,z[1],method='Nelder-Mead',options={'xatol':1e-11,'fatol':1e-12,'maxiter':500});p=v(r.x);assert np.linalg.norm(p)==np.linalg.norm(p)
 for i,k,n,p0 in g.surfaces():
    if 'skin'not in g.nodes[i]:continue
    at=p0['attributes'];P=g.array(at['POSITION']);F=g.triangles(n,p0);j=np.hstack([g.array(at[k])for k in at if k.startswith('JOINTS_')]).astype(int);ws=np.hstack([g.array(at[k])for k in at if k.startswith('WEIGHTS_')]);joint_ids=np.asarray(g.doc['skins'][g.nodes[i]['skin']]['joints']);W=np.zeros((len(P),len(joint_ids)))
    for k in range(j.shape[1]):np.add.at(W,(np.arange(len(P)),j[:,k]),ws[:,k])
    W/=W.sum(1,keepdims=True);sel=(np.isin(joint_ids[j],arm[:2])&(ws>0)).any(1)
    if not sel.any():continue
    K=np.hstack([P,W]+[g.array(k['POSITION'])for k in p0.get('targets',[])if 'POSITION'in k]);_,first,ix=np.unique(K,axis=0,return_index=True,return_inverse=True);assert np.array_equal(sel,sel[first[ix]]);I=ix[F];SS=sel[F].any(1);token=f'o{len(owners)+1}'
    owners.append({'owner':n,'actual_raw_V':len(P),'actual_T':len(F),'deformation_compatible_weld_V':len(first),'affected_raw_V':int(sel.sum()),'affected_weld_V':int(sel[first].sum()),'affected_T':int(SS.sum()),'private_token':token})
    for k,v0 in [('I',I),('first',first),('ix',ix),('affected',sel),('selected',SS)]:private[token+'_'+k]=v0
 np.savez_compressed(D/'private-affected-domain.npz',**private)
 rec={'development_static_pole_clavicle_local':p.tolist(),'source_dev_angular_RMS_deg':float(np.degrees(np.sqrt(score(r.x)))),'source_dev_fixed_pole_min_projected_norm':float(np.linalg.norm(p-(ax@p)[:,None]*ax,axis=1).min()),'actual_affected_owners':owners,'source_total_native_owners':len(list(g.surfaces())),'source_private_domain_sha256':SHA(D/'private-affected-domain.npz')}
 (D/'domain-qualification.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
if __name__=='__main__':main()
