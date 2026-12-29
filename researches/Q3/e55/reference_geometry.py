"""Independent reference from direct per-face section segments and geometric endpoint tolerance clustering."""
import numpy as np
from scipy.spatial import cKDTree
CLUSTER=1e-6;TOUCH=1e-7
def orient(a,b,c):
    u=b-a;v=c-a;return float(u[0]*v[1]-u[1]*v[0])
def hit(a,b,c,d):
    if np.any(np.maximum(a,b)+TOUCH<np.minimum(c,d))or np.any(np.maximum(c,d)+TOUCH<np.minimum(a,b)):return False
    e=max(1.,float(np.linalg.norm(b-a)),float(np.linalg.norm(d-c)))*TOUCH
    z=[orient(a,b,c),orient(a,b,d),orient(c,d,a),orient(c,d,b)]
    return min(z[:2])<=e and max(z[:2])>=-e and min(z[2:])<=e and max(z[2:])>=-e
def contains(poly,p):
    a=poly;b=np.roll(poly,-1,axis=0);x,y=p;ok=(a[:,1]>y)!=(b[:,1]>y)
    xi=np.divide((y-a[:,1])*(b[:,0]-a[:,0]),b[:,1]-a[:,1],out=np.zeros(len(a)),where=ok)+a[:,0]
    return bool(np.sum(ok&(x<xi))%2)
def loop_info(loops):
    ambiguous=False
    for i,p in enumerate(loops):
        for j in range(len(p)):
            for k in range(j+1,len(p)):
                if k in (j,(j+1)%len(p))or j==(k+1)%len(p):continue
                if hit(p[j],p[(j+1)%len(p)],p[k],p[(k+1)%len(p)]):ambiguous=True
        for q in loops[i+1:]:
            for j in range(len(p)):
                for k in range(len(q)):
                    if hit(p[j],p[(j+1)%len(p)],q[k],q[(k+1)%len(q)]):ambiguous=True
    if ambiguous:return {'simple_nonintersecting':False,'parity_area_mm2':None,'holes':None,'loops':len(loops)}
    dep=[sum(contains(q,p[0])for j,q in enumerate(loops)if i!=j)for i,p in enumerate(loops)]
    area=lambda p:abs(float((p[:,0]@np.roll(p[:,1],-1)-p[:,1]@np.roll(p[:,0],-1))*.5))
    a=float(sum((-1 if d%2 else 1)*area(p)for p,d in zip(loops,dep)))
    return {'simple_nonintersecting':True,'parity_area_mm2':a,'holes':int(sum(d%2 for d in dep)),'loops':len(loops)}
def reference(Q,F,plane,orientation_ok):
    tr=Q[F];dist=tr[:,:,2]-plane;sel=(dist.min(1)<0)&(dist.max(1)>0)
    faces=tr[sel];ds=dist[sel];seg=[];signed=[];valid=True
    for t,d in zip(faces,ds):
        pts=[]
        for i,j in ((0,1),(1,2),(2,0)):
            if d[i]*d[j]<0:
                u=abs(d[i])/(abs(d[i])+abs(d[j]));pts.append(t[i,:2]*(1-u)+t[j,:2]*u)
        if len(pts)!=2 or np.linalg.norm(pts[1]-pts[0])<=1e-8:valid=False;break
        a,b=pts;seg.append([a,b]);face_normal=np.cross(t[1]-t[0],t[2]-t[0]);direction=np.cross([0.,0.,1.],face_normal)[:2]
        if (b-a)@direction<0:a,b=b,a
        signed.append(float((a[0]*b[1]-a[1]*b[0])*.5))
    rec={'crossing_T':int(sel.sum()),'min_actual_source_plane_vertex_distance_mm':float(np.min(abs(Q[:,2]-plane))),'all_triangle_segments_valid':valid,'closed_graph':False,'reference_loop_count':None,'reference_holes':None,'reference_area_qualified':False}
    if not valid or len(seg)<8:return rec
    arr=np.asarray(seg,float);p=arr.reshape(-1,2);pairs=cKDTree(p).query_pairs(CLUSTER,output_type='ndarray')
    # Every endpoint must have exactly one other actual geometric endpoint. More is ambiguous, not welded.
    deg=np.bincount(pairs.ravel(),minlength=len(p))if len(pairs) else np.zeros(len(p),int)
    if not np.all(deg==1):return rec
    ids=np.empty(len(p),int);nodes=[]
    for j,(a,b)in enumerate(pairs):ids[a]=ids[b]=j;nodes.append((p[a]+p[b])*.5)
    G=ids.reshape(-1,2);nodes=np.asarray(nodes);adj=[[]for z in nodes]
    if np.any(G[:,0]==G[:,1]):return rec
    for a,b in G:adj[a].append(int(b));adj[b].append(int(a))
    if any(len(z)!=2 or len(set(z))!=2 for z in adj):return rec
    seen=set();loops=[]
    for start in range(len(nodes)):
        if start in seen:continue
        cyc=[start];prev=start;cur=min(adj[start])
        while cur!=start:
            if cur in seen or cur in cyc:return rec
            cyc.append(cur);nx=[z for z in adj[cur]if z!=prev]
            if len(nx)!=1:return rec
            prev,cur=cur,nx[0]
        if len(cyc)<3:return rec
        seen.update(cyc);loops.append(nodes[cyc])
    info=loop_info(loops);area=info['parity_area_mm2'];sarea=abs(float(sum(signed)))
    area_ok=bool(info['simple_nonintersecting']and orientation_ok and area is not None and area>0 and abs(area-sarea)<=max(1e-5,1e-8*area))
    rec.update({'closed_graph':True,'reference_loop_count':len(loops),'reference_holes':info['holes']if area_ok else None,'reference_area_qualified':area_ok,'reference_width_x_mm':float(np.ptp(p[:,0])),'reference_width_y_mm':float(np.ptp(p[:,1])),'reference_raw_path_perimeter_mm':float(np.linalg.norm(arr[:,1]-arr[:,0],axis=1).sum()),'reference_parity_area_mm2':area if area_ok else None,'reference_oriented_source_boundary_area_mm2':sarea,'reference_geometric_cluster_max_mm':float(np.max(np.linalg.norm(p[pairs[:,0]]-p[pairs[:,1]],axis=1))),'reference_simple_nonintersecting':info['simple_nonintersecting']})
    return rec
