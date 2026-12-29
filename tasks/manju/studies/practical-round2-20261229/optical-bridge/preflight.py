import sys,json,hashlib
from collections import defaultdict,Counter,deque
from pathlib import Path
import numpy as np,cv2
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB,join
from base.qa.render_views import Camera,raster
D=Path(__file__).parent;P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));A=PosedGLB(P);parts={p.name:p for p in A.parts()};surf={n:(i,p)for i,k,n,p in A.surfaces()}
def ring_topo(points,faces):
    q,inv=np.unique(np.asarray(points,np.float32),axis=0,return_inverse=True);F=inv[faces];d=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);e,n=np.unique(np.sort(d,axis=1),axis=0,return_counts=True);keys={tuple(x)for x in e[n==1]};g={int(u):int(v)for u,v in d if tuple(sorted((u,v)))in keys};s=set(g);loops=[]
    while s:
        start=min(s);k=start;a=[]
        while True:
            s.remove(k);a.append(k);k=g[k]
            if k==start:break
        loops.append(np.asarray(a,int))
    return q.astype(float),inv,F,loops
def cyclic_align(a,b):
    options=[]
    for rev in [False,True]:
        B=b[::-1]if rev else b
        for j in range(len(b)):
            bb=np.roll(B,j,axis=0);options.append((float(np.sum((a-bb)**2)),rev,j))
    return min(options)
head=parts['head/0'];hq,hi,hf,hloops=ring_topo(head.points,head.triangles);hn,hprim=surf['head/0'];rawhp=A.array(hprim['attributes']['POSITION'])
out={'source_sha256':hashlib.sha256(P.read_bytes()).hexdigest(),'scope':'Actual prefit old head/optical rings and native original surface projection; no new geometry or fit.'}
private={}
for side,sgn in [('R',-1),('L',1)]:
    skin=next(x for x in hloops if hq[x,0].mean()*sgn>.03 and len(x)==36)
    eye=parts[f'eye.{side}/0'];eq,ei,ef,eloops=ring_topo(eye.points,eye.triangles);assert len(eloops)==1 and len(eloops[0])==36;erim=eloops[0]
    # BFS from largest valence center, native topology graph.
    adj=defaultdict(set)
    for f in ef:
        for u,v in zip(f,np.roll(f,-1)):adj[int(u)].add(int(v));adj[int(v)].add(int(u))
    center=max(adj,key=lambda k:len(adj[k]));dist={center:0};todo=deque([center])
    while todo:
        u=todo.popleft()
        for v in adj[u]:
            if v not in dist:dist[v]=dist[u]+1;todo.append(v)
    layer={k:np.array([i for i,d in dist.items()if d==k],int)for k in sorted(set(dist.values()))}
    # ring ordering: each per-layer induced cyclic graph; align each close inner ring to same outer angular sequence.
    # Native positions mapped raw to full order; choose minimum squared distance cyclic shift for ring correspondences.
    eye_order=erim
    _,rev,shift=cyclic_align(eq[eye_order],hq[skin]);sk0=skin[::-1]if rev else skin;skin_order=np.roll(sk0,shift)
    # Build per-layer ordered ring along the outer row. Native annulus ring topology; choose actual radial direct edge alignment,
    # enumerate cyclic/reversed correspondences and require all corresponding radial connections.
    ordered={max(layer):eye_order};valid_offsets=[]
    for k in range(max(layer)-1,0,-1):
        vals=set(layer[k].tolist());start=min(vals);seq=[start];prev=None
        cur=start
        while True:
            opts=[v for v in adj[cur]if v in vals and v!=prev]
            assert len(opts) in [1,2],(k,cur,opts)
            nxt=min(opts)
            if nxt==start:break
            assert nxt not in seq
            seq.append(nxt);prev,cur=cur,nxt
        if len(seq)!=36:
            # first direction at start must not point directly back after second; retry other neighbor
            raise ValueError((side,k,len(seq)))
        seq=np.array(seq,int);outer=ordered[k+1];cand=[]
        for rev1 in [False,True]:
            raw=seq[::-1]if rev1 else seq
            for off in range(36):
                v=np.roll(raw,off)
                if all(int(x) in adj[int(y)]for x,y in zip(v,outer)):
                    cost=float(np.sum((eq[v]-eq[outer])**2))
                    cand.append((cost,rev1,off,v))
        assert cand,(side,k)
        best=min(cand,key=lambda x:x[0]);ordered[k]=best[3];valid_offsets.append({'from_ring':k,'to_ring':k+1,'radial_connected_matches':len(cand),'selected_offset':best[2]})
    raw_eye=A.array(surf[eye.name][1]['attributes']['POSITION']); rawp=np.asarray(raw_eye,float)
    # Posed raw-index->physical map exact; skin raw representative for each rim point uses matching joint weight tuples.
    raw_to_phys_eye=ei;eye_rows={k:np.array([np.flatnonzero(raw_to_phys_eye==v)[0] for v in seq],int)for k,seq in ordered.items()}
    skin_raw=np.array([np.flatnonzero(hi==v)[0]for v in skin_order],int)
    # local chart PCA of actual skin loop, center at old optic center. Plane normal sign irrelevant, use native radial order.
    B=hq[skin_order];C=eq[center];axes=np.linalg.svd(B-B.mean(0),full_matrices=False)[2][:2];chart=lambda x:(x-C)@axes.T*1000
    bp=chart(B).astype(np.float32)
    ringinfo=[]
    for k in sorted(ordered):
        X=eq[ordered[k]];xy=chart(X);m=np.array([cv2.pointPolygonTest(bp,tuple(map(float,u)),True)for u in xy])
        gap=np.linalg.norm(B-X,axis=1)*1000
        ringinfo.append({'ring':k,'center_to_ring_radius_mean_mm':float(np.linalg.norm(xy,axis=1).mean()),'skin_chart_containment_signed_mm_min_p50_max':np.percentile(m,[0,50,100]).tolist(),'distance_to_skin_matched_vertices_mm_p50_max':np.percentile(gap,[50,100]).tolist()})
    ep=A.array(surf[eye.name][1]['attributes']['POSITION']);eJ=A.array(surf[eye.name][1]['attributes']['JOINTS_0']);eW=A.array(surf[eye.name][1]['attributes']['WEIGHTS_0']);hJ=A.array(hprim['attributes']['JOINTS_0']);hW=A.array(hprim['attributes']['WEIGHTS_0']);last=eye_rows[max(ordered)]
    # Raw source skin and optical node binding transforms identity?
    sameJ=np.array_equal(eJ[last],hJ[skin_raw]);sameW=np.array_equal(eW[last],hW[skin_raw])
    if not sameJ:
        raise ValueError('raw boundary joint tuple not exact; requires explicit owner rebind')
    if not sameW:raise ValueError('raw boundary weights not exact')
    out[side]={'actual_center_valence':len(adj[center]),'center_physical_id':center,'native_ring_counts':{str(k):len(x)for k,x in layer.items()},'skin_loop_V':len(skin),'eye_loop_V':len(erim),'skin_loop_reverse_for_eye_order':bool(rev),'skin_loop_cyclic_shift':shift,'radial_order':valid_offsets,'raw_rim_J_exact':sameJ,'raw_rim_W_exact':sameW,'raw_skin_to_world_max_mm':float(np.linalg.norm(rawhp-head.points,axis=1).max()*1000),'raw_eye_to_world_max_mm':float(np.linalg.norm(ep-eye.points,axis=1).max()*1000),'ring_measurement':ringinfo}
    private[side]={'skin_raw_ids':skin_raw.tolist(),'eye_raw_rows':{str(k):v.tolist()for k,v in eye_rows.items()},'eye_center_raw_id':int(np.flatnonzero(ei==center)[0]),'skin_loop_world_m':B.tolist(),'axis_rows':axes.tolist()}
# Original visible eye triangle occupancy by actual native radial ring bands, same source gauge.
pp=[p for p in parts.values()if not p.name.startswith('hair.')];J,F,o=join(pp);offsets=np.r_[0,np.cumsum([len(p.triangles)for p in pp])];off={p.name:offsets[i]for i,p in enumerate(pp)}
yr=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'))['yaw'];vis=[]
for f in [0,45,70,90,138]:
    cam=Camera([0,1.45,0],.38,float(yr[f]),0,(380,320));hit,bar,near=raster(cam(J),F,cam.size,np.array([not p.two_sided for p in pp])[o]);row={'frame':f,'yaw':float(yr[f]),'sides':{}}
    for side in ('R','L'):
        nm=f'eye.{side}/0';eye=parts[nm]; rr=private[side]['eye_raw_rows']; idx=np.zeros(len(eye.points),int)
        for k, ids in rr.items():idx[ids]=int(k)
        tf=idx[eye.triangles].max(1);start=off[nm];owner=(hit>=start)&(hit<start+len(tf));diag=tf[hit[owner]-start]
        row['sides'][side]={'eye_visible_pixels':int(owner.sum()),'actual_visible_pixels_by_outer_ring':{str(k):int((diag==k).sum())for k in sorted(set(tf.tolist()))}}
    vis.append(row)
out['original_visible_eye_bands']=vis
(D/'private-native-rings.json').write_text(json.dumps(private,indent=2)+'\n')
(D/'preflight.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
