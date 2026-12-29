"""Same posed original planar native surface, one owner retessellation with raw parent lineage."""
from pathlib import Path
import hashlib,json,subprocess,time,numpy as np
from strict_crossing_gate import cross_exact,penetrating
from crossing_witness_visibility import strict_segments
D=Path(__file__).parent
LINE_TOL_M=1e-7;MERGE_M=1e-10;BARY_TOL=1e-10
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def subdivide(P,F):
    out=P.tolist();edge={};child=[];parents=[]
    def mid(i,j):
        k=tuple(sorted((int(i),int(j))))
        if k not in edge:
            edge[k]=len(out);out.append(((P[k[0]]+P[k[1]])*.5).tolist())
        return edge[k]
    for i,(a,b,c) in enumerate(F):
        ab,bc,ca=mid(a,b),mid(b,c),mid(c,a)
        child.extend(((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)));parents.extend((i,)*4)
    Z=np.asarray(out);G=np.asarray(child,int);parent=np.asarray(parents,int)
    old=P[F];new=Z[G].reshape(len(F),4,3,3)
    n0=np.cross(old[:,1]-old[:,0],old[:,2]-old[:,0]);n1=np.cross(new[:,:,1]-new[:,:,0],new[:,:,2]-new[:,:,0])
    norm=np.linalg.norm(n0,axis=1);nn=np.linalg.norm(n1,axis=2)
    plane=np.max(abs(np.einsum('ij,iklj->ikl',n0/norm[:,None],new-old[:,None,None,0])))
    area=np.max(np.linalg.norm(n1.sum(1)-n0,axis=1)/norm);quarter=np.max(abs(nn/(norm[:,None]*.25)-1))
    miderr=max(float(np.linalg.norm(Z[i]-(P[k[0]]+P[k[1]])*.5))for k,i in edge.items())
    orient=bool(np.all(np.einsum('ij,ikj->ik',n0,n1)>0))
    return Z,G,parent,{'original_vertex_count':len(P),'midpoint_count':len(edge),'child_face_count':len(G),'original_vertices_exact':bool(np.array_equal(Z[:len(P)],P)),'four_child_per_parent_exact':bool(np.array_equal(parent,np.repeat(np.arange(len(F)),4))),'actual_max_midpoint_error_m':miderr,'actual_max_child_parent_plane_error_m':float(plane),'actual_max_relative_oriented_area_error':float(area),'actual_max_relative_quarter_area_error':float(quarter),'all_child_winding_oriented_parent':orient}
def bary(tri,X):
    x=tri[0];u=tri[1]-x;v=tri[2]-x;w=X-x
    a=u@u;b=v@v;c=u@v;den=a*b-c*c;assert den>0
    s=(b*(w@u)-c*(w@v))/den;t=(a*(w@v)-c*(w@u))/den
    n=np.cross(u,v);err=np.max(abs(w@(n/np.linalg.norm(n))))
    return np.c_[1-s-t,s,t],float(err)
def clip_line(S,tri,lo=0.,hi=1.):
    # Linear barycentric inequalities along supplied source line, including triangle boundaries.
    baryv,plane=bary(tri,S);assert plane<=LINE_TOL_M
    for a,b in zip(baryv[0],baryv[1]):
        d=b-a
        if abs(d)<=1e-15:
            if a < -BARY_TOL:return None
        elif d>0:lo=max(lo,(-BARY_TOL-a)/d)
        else:hi=min(hi,(-BARY_TOL-a)/d)
    return (float(lo),float(hi))if hi>lo else None
def interval_union(intervals):
    merged=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if merged and a<=merged[-1][1]+MERGE_M:
            # Tolerance joins at most 1e-10m; do not count the numerical gap itself.
            if a>merged[-1][1]:merged.append([float(a),float(b)])
            else:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([float(a),float(b)])
    return float(sum(b-a for a,b in merged)),len(merged)
def main():
    subprocess.run(['sha256sum','-c','prospective-lock.sha256'],cwd=D,check=True)
    q=json.loads((D/'qualification.json').read_text());assert q['all_source_pass'];rows=[]
    for z in q['blocks']:
        tag=z['block'];p=D/'private'/f'{tag}-parent.npz';assert sha(p)==z['source_parent_private_input_sha256'];x=np.load(p);pa,fa,pb,fb=x['pa'],x['fa'],x['pb'],x['fb'];base=x['original_pair'];parent_seg=x['original_segments']
        assert [arsha(pa),arsha(pb)]==z['actual_original_pose_world_hashes']and [arsha(fa),arsha(fb)]==z['actual_original_raw_index_hashes'] and [arsha(x['lia']),arsha(x['lib'])]==z['original_source_face_lineage_hashes']
        assert len(base)==len(parent_seg)==z['actual_original_parent_strict_pair_count']
        t=time.process_time();pc,fc,par,same=subdivide(pa,fa);subcpu=time.process_time()-t
        t=time.process_time();child=cross_exact(pc,fc,pb,fb);strictcpu=time.process_time()-t
        glob=child+np.array([0,len(fc)]);seg,qual,detail=strict_segments(np.vstack([pc,pb]),np.vstack([fc,fb+len(pc)]),glob)
        assert len(child)==len(qual) and len(np.unique(child,axis=0))==len(child);length=np.linalg.norm(seg[:,1]-seg[:,0],axis=1)
        child_by={}
        for ix,(a,b)in enumerate(child):child_by.setdefault((int(par[a]),int(b)),[]).append(ix)
        baseline={tuple(map(int,r)):j for j,r in enumerate(base)};novel=sorted(set(child_by)-set(baseline))
        ref_len=np.linalg.norm(parent_seg[:,1]-parent_seg[:,0],axis=1);per=[];maxline=0.;max_out=0.;unproven=0;new_plane=0.
        for (a,b),j in baseline.items():
            S=parent_seg[j];L=ref_len[j];axis=(S[1]-S[0])/L;ids=child_by.get((a,b),[]);ints=[];raw=0.;inc=[];rep=[]
            for i in ids:
                if not qual[i]:continue
                o=seg[i]-S[0];t0=o@axis;err=float(np.max(np.linalg.norm(o-t0[:,None]*axis,axis=1)));ext=float(max(0,-t0.min(),t0.max()-L));maxline=max(maxline,err);max_out=max(max_out,ext)
                if err>LINE_TOL_M or ext>LINE_TOL_M:unproven+=1;continue
                lo,hi=np.clip(np.sort(t0),0,L);ints.append((float(lo),float(hi)));raw+=float(length[i])
            # Independent inclusive clipping of actual original source parent segment against all four actual child triangles.
            for k in range(4*a,4*a+4):
                r=clip_line(S,pc[fc[k]])
                if r is not None:
                    inc.append((r[0]*L,r[1]*L))
                    if k not in {int(child[i,0])for i in ids if qual[i]}:rep.append((r[0]*L,r[1]*L))
            union,_=interval_union(ints);inclusive,_=interval_union(inc);without,_=interval_union(rep)
            per.append({'parent_a':a,'other_b':b,'source_parent_segment_mm':float(L*1000),'actual_child_strict_pair_count':len(ids),'qualified_child_strict_raw_sum_mm':raw*1000,'actual_strict_child_interval_union_mm':union*1000,'actual_inclusive_clipped_child_union_mm':inclusive*1000,'actual_inclusive_intervals_in_nonstrict_children_mm':without*1000,'strict_missing_mm':max(0,(L-union)*1000),'inclusive_missing_mm':max(0,(L-inclusive)*1000)})
        newrows=[]
        for a,b in novel:
            ids=child_by[(a,b)];A=pa[fa[a]];B=pb[fb[b]];strictParent=bool((penetrating(A[None],B[None])|penetrating(B[None],A[None]))[0]);ok=not strictParent;raw=0.;max_err=0.;min_bary=1.;original_len=None
            for i in ids:
                if not qual[i]:ok=False;continue
                S=seg[i];ba,e0=bary(A,S);bb,e1=bary(B,S);e=max(e0,e1);mn=float(min(ba.min(),bb.min()));max_err=max(max_err,e);min_bary=min(min_bary,mn);raw+=float(length[i])
                nested=bool(e<=LINE_TOL_M and mn>=-1e-7)
                ca=clip_line(S,A,-np.inf,np.inf)if nested else None;cb=clip_line(S,B,-np.inf,np.inf)if nested else None
                if ca is not None and cb is not None:
                    ll=max(ca[0],cb[0]);hh=min(ca[1],cb[1]);proof=hh>ll and ll<=1e-7 and hh>=1-1e-7
                    if proof:
                        l0=(hh-ll)*float(length[i]);original_len=max(original_len or 0,l0)
                    else:ok=False
                else:ok=False
            new_plane=max(new_plane,max_err)
            newrows.append({'parent_a':a,'other_b':b,'original_parent_direct_strict_positive':strictParent,'actual_child_strict_count':len(ids),'child_raw_segment_length_mm':raw*1000,'all_proven_inside_actual_original_parent_intersection':ok,'source_inclusive_parent_segment_length_mm_if_qualified':original_len*1000 if ok and original_len is not None else None,'max_parent_plane_error_m':max_err,'minimum_original_parent_barycentric_weight':min_bary})
        original_total=float(ref_len.sum()*1000);raw_total=float(np.nansum(length)*1000);union=float(sum(r['actual_strict_child_interval_union_mm']for r in per));inc=float(sum(r['actual_inclusive_clipped_child_union_mm']for r in per))
        s={'block':tag,'source':z['source'],'actual_source_parent_strict_pairs':len(base),'actual_positive_child_strict_pairs':len(child),'actual_mapped_unique_strict_parent_labels':len(child_by),'actual_original_parent_labels_covered':sum(r['actual_child_strict_pair_count']>0 for r in per),'actual_novel_parent_labels':len(novel),'novel_parent_all_proven_on_original':all(r['all_proven_inside_actual_original_parent_intersection']for r in newrows),'original_segment_length_raw_sum_mm':original_total,'actual_all_child_raw_segment_length_mm':raw_total,'actual_strict_parent_interval_union_length_mm':union,'actual_inclusive_parent_interval_union_length_mm':inc,'actual_original_parent_strict_union_coverage_fraction':union/original_total,'actual_original_parent_inclusive_union_coverage_fraction':inc/original_total,'actual_max_original_parent_strict_missing_mm':max(r['strict_missing_mm']for r in per),'actual_max_original_parent_inclusive_missing_mm':max(r['inclusive_missing_mm']for r in per),'parents_with_strict_missing_gt_1e_4mm':sum(r['strict_missing_mm']>1e-4 for r in per),'actual_original_parent_missing_strict_but_inclusive_recovers':sum(r['strict_missing_mm']>1e-4 and r['inclusive_missing_mm']<=1e-4 and r['actual_inclusive_intervals_in_nonstrict_children_mm']>0 for r in per),'actual_child_segment_qualified_count':int(qual.sum()),'actual_child_all_segments_qualified':bool(qual.all() and length.min()>1e-10),'actual_max_child_source_line_residual_m':maxline,'actual_max_child_interval_extension_m':max_out,'actual_unproven_strict_child_intervals':unproven,'actual_novel_child_parent_plane_error_m':new_plane,'raw_count_relative_change_fraction':len(child)/len(base)-1,'raw_length_relative_change_fraction':raw_total/original_total-1,'same_surface_proof':same,'subdivision_CPU_seconds':subcpu,'actual_child_strict_CPU_seconds':strictcpu}
        rows.append(s);p=D/'private'/f'{tag}-diagnostic.npz';np.savez_compressed(p,pc=pc,fc=fc,parent=par,child_pairs=child,child_segments=seg,child_qualified=qual);dump(D/'private'/f'{tag}-parent-interval-receipt.json',{'original_parent_records':per,'novel_parent_records':newrows})
        print(tag,s,flush=True)
    samegood=all(x['same_surface_proof']['original_vertices_exact']and x['same_surface_proof']['four_child_per_parent_exact']and x['same_surface_proof']['all_child_winding_oriented_parent']and x['same_surface_proof']['actual_max_midpoint_error_m']<=1e-15 and x['same_surface_proof']['actual_max_child_parent_plane_error_m']<=1e-12 and max(x['same_surface_proof']['actual_max_relative_oriented_area_error'],x['same_surface_proof']['actual_max_relative_quarter_area_error'])<=1e-10 for x in rows)
    gates={'exact_same_original_planar_surface_and_four_children':len(rows)==3 and samegood,'all_child_strict_segments_qualified_and_source_lineage_proven':all(x['actual_child_all_segments_qualified']and x['actual_unproven_strict_child_intervals']==0 and x['actual_max_child_source_line_residual_m']<=LINE_TOL_M and x['actual_max_child_interval_extension_m']<=LINE_TOL_M for x in rows),'all_original_strict_parent_identities_preserved':all(x['actual_original_parent_labels_covered']==x['actual_source_parent_strict_pairs'] for x in rows),'no_new_strict_parent_labels':all(x['actual_novel_parent_labels']==0 for x in rows),'inclusive_parent_union_same_and_all_novel_inside_original_surface':all(x['actual_original_parent_inclusive_union_coverage_fraction']>=1-1e-8 and x['actual_max_original_parent_inclusive_missing_mm']<=1e-4 and x['novel_parent_all_proven_on_original'] for x in rows),'strict_child_union_parent_geometry_preservation':all(x['actual_original_parent_strict_union_coverage_fraction']>=.999 and x['actual_max_original_parent_strict_missing_mm']<=1e-4 for x in rows),'practical_raw_count_sensitivity_and_length_more_stable':all(x['raw_count_relative_change_fraction']>=.20 and abs(x['raw_length_relative_change_fraction'])<abs(x['raw_count_relative_change_fraction'])for x in rows)}
    dump(D/'result.json',{'scope':'Three actual original hair-owner source surface blocks and shared native-edge midpoint retessellation of lower owner after original pose; exact same geometric piecewise planar surface audit. Parent interval union not globally unique severity, strict edge labels and geometry separately.','blocks':rows,'gates':{k:bool(v)for k,v in gates.items()},'pass_count':sum(gates.values())});print(gates,flush=True)
if __name__=='__main__':main()
