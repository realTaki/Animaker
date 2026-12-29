from qualify import *
def main():
 s=Role(S,True);q=Role(T,False);g=q.g;t0=time.monotonic();keys=s.g.clip_keys(SRC_CLIP);L=s.g.clip_length(SRC_CLIP);r=[]
 # Input source original native authored exact key roster only (future held are fractional state samples, not candidate).
 for tm in keys:
    phase=float(tm/L);w=s.g.world(moved=s.g._at_time(SRC_CLIP,float(tm)));v=[]
    for a,k in s.arm.items():
       p,e,h=[w[i][:3,3]for i in k];d=np.linalg.norm(h-p);ls=s.lengths[a];lt=q.lengths[a];goal=d*sum(lt)/sum(ls);along=(lt[0]**2+goal*goal-lt[1]**2)/(2*goal);rad=float(np.sqrt(max(0,lt[0]**2-along**2)));v.append({'side':a,'fraction':float(d/sum(ls)),'engineered_target_circle_radius_mm':rad*1000,'within_target_lengths':bool(abs(lt[0]-lt[1])<goal<sum(lt))})
    r+=v
 desc={q.arm[s][0]for s in 'lr'};queue=list(desc)
 while queue:
    i=queue.pop()
    for j in g.nodes[i].get('children',[]):
       if j not in desc:desc.add(j);queue.append(j)
 owners=[];private={}
 for i,k,n,p in g.surfaces():
    at=p['attributes'];P=g.array(at['POSITION']);F=g.triangles(n,p);W=None
    if 'skin'in g.nodes[i]:
       sk=g.doc['skins'][g.nodes[i]['skin']];js=np.hstack([g.array(at[k])for k in at if k.startswith('JOINTS_')]).astype(int);ws=np.hstack([g.array(at[k])for k in at if k.startswith('WEIGHTS_')]);joint_ids=np.asarray(sk['joints']);W=np.zeros((len(P),len(joint_ids)))
       for k in range(js.shape[1]):np.add.at(W,(np.arange(len(P)),js[:,k]),ws[:,k])
       W/=W.sum(1,keepdims=True);sel=(np.isin(joint_ids[js],list(desc))&(ws>0)).any(1)
    else:sel=np.full(len(P),i in desc)
    if not sel.any():continue
    K=np.hstack([P]+([W]if W is not None else[])+[g.array(x['POSITION'])for x in p.get('targets',[])if 'POSITION'in x]);_,first,ix=np.unique(K,axis=0,return_index=True,return_inverse=True);assert np.array_equal(sel,sel[first[ix]])
    I=ix[F];SS=sel[F].any(1);token=f'o{len(owners)+1}';owners.append({'owner':n,'actual_raw_V':len(P),'actual_T':len(F),'deformation_compatible_weld_V':len(first),'affected_raw_V':int(sel.sum()),'affected_weld_V':int(sel[first].sum()),'affected_T':int(SS.sum()),'private_token':token})
    for k,x in [('I',I),('first',first),('ix',ix),('affected',sel),('selected',SS)]:private[token+'_'+k]=x
 np.savez_compressed(D/'private-affected-domain.npz',**private)
 out={'source_exact_key_count':len(keys),'actual_input_source_key_all_sides_reachable':all(x['within_target_lengths']for x in r),'actual_input_source_key_min_target_circle_radius_mm':min(x['engineered_target_circle_radius_mm']for x in r),'actual_input_source_key_max_source_reach_fraction':max(x['fraction']for x in r),'actual_target_affected_descendants':len(desc),'actual_target_native_affected_owners':owners,'actual_target_all_native_owners':len(list(g.surfaces())),'target_affected_domain_sha256':SHA(D/'private-affected-domain.npz'),'elapsed_s':time.monotonic()-t0}
 (D/'domain-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
