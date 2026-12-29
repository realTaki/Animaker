"""One fixed actual source mesh measurement A nearest12 hull or B edge-lineage section."""
from pathlib import Path
import sys,hashlib,json,time,subprocess
import numpy as np
from scipy.spatial import ConvexHull,QhullError
D=Path(__file__).parent;TOL=1e-7
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def shoelace(P):
    x=P[:,0];y=P[:,1];return float(.5*abs(np.sum(x*np.roll(y,-1)-y*np.roll(x,-1))))
def cross2(a,b):return float(a[0]*b[1]-a[1]*b[0])
def contact(a,b,c,d):
    # Separate parametric segment intersection with tolerance from reference orientation checks.
    u=b-a;v=d-c;w=c-a;det=cross2(u,v);e=TOL*max(1.,np.linalg.norm(u),np.linalg.norm(v))
    if abs(det)>e:
        s=cross2(w,v)/det;t=cross2(w,u)/det
        return -TOL<=s<=1+TOL and -TOL<=t<=1+TOL
    if abs(cross2(w,u))>e:return False
    n=u@u
    if n<=0:return True
    st=np.array([(c-a)@u,(d-a)@u])/n
    return st.min()<=1+TOL and st.max()>=-TOL
def winding_contains(poly,p):
    a=poly-p;b=np.roll(a,-1,axis=0);z=np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],np.sum(a*b,axis=1));return bool(abs(z.sum())>np.pi)
def polygon_data(loops):
    simple=True
    for i,p in enumerate(loops):
        for j in range(len(p)):
            for k in range(j+1,len(p)):
                if k==(j+1)%len(p)or j==(k+1)%len(p):continue
                if contact(p[j],p[(j+1)%len(p)],p[k],p[(k+1)%len(p)]):simple=False
        for q in loops[i+1:]:
            for j in range(len(p)):
                for k in range(len(q)):
                    if contact(p[j],p[(j+1)%len(p)],q[k],q[(k+1)%len(q)]):simple=False
    if not simple:return False,None,None
    dep=[sum(winding_contains(q,p[0]) for j,q in enumerate(loops)if j!=i)for i,p in enumerate(loops)]
    return True,int(sum(v%2 for v in dep)),float(sum(shoelace(p)*(-1 if v%2 else 1)for p,v in zip(loops,dep)))
def measure_A(Q,F,z):
    dist=abs(Q[:,2]-z);ids=np.lexsort((np.arange(len(Q)),dist))[:12];p=Q[ids,:2]
    data={'mode':'adaptive nearest twelve actual physical vertices','source_measurement_qualified':False,'actual_selected_vertices':len(ids),'adaptive_slab_half_width_mm':float(dist[ids].max()),'slab_half_width_as_axis_fraction':float(dist[ids].max()/np.ptp(Q[:,2]))}
    try:h=ConvexHull(p)
    except QhullError:return data,None
    if h.volume<=0:return data,None
    v=p[h.vertices];data.update({'source_measurement_qualified':True,'width_x_mm':float(np.ptp(v[:,0])),'width_y_mm':float(np.ptp(v[:,1])),'raw_path_perimeter_mm':float(h.area),'parity_area_mm2':float(h.volume),'loop_count':1,'holes':0})
    return data,{'xy':v,'offsets':np.array([0,len(v)]),'selected_vertices':ids}
def measure_B(Q,F,z):
    d=Q[:,2]-z;tri=d[F];cross=np.flatnonzero((tri.min(1)<0)&(tri.max(1)>0))
    data={'mode':'exact shared original physical triangle-edge section stitch','source_measurement_qualified':False,'actual_crossing_T':len(cross),'literal_source_plane_intersection':True}
    edge_points={};adj={};segments=[];max_plane=0.
    for k in cross:
        tri=F[k];es=[]
        for ia,ib in ((0,1),(1,2),(2,0)):
            a,b=sorted((int(tri[ia]),int(tri[ib])))
            if d[a]*d[b]<0:
                e=(a,b)
                if e not in edge_points:
                    t=(z-Q[a,2])/(Q[b,2]-Q[a,2]);assert 0<t<1
                    P=Q[a]+t*(Q[b]-Q[a]);max_plane=max(max_plane,abs(float(P[2]-z)));edge_points[e]=P[:2]
                es.append(e)
        if len(es)!=2 or es[0]==es[1]:return data,None
        a,b=es;segments.append((a,b));adj.setdefault(a,[]).append(b);adj.setdefault(b,[]).append(a)
    if not len(segments)or any(len(v)!=2 or len(set(v))!=2 for v in adj.values()):return data,None
    done=set();loops=[]
    for seed in sorted(adj):
        if seed in done:continue
        cyc=[seed];cur=min(adj[seed]);prev=seed
        while cur!=seed:
            if cur in done or cur in cyc:return data,None
            cyc.append(cur);nb=[v for v in adj[cur]if v!=prev]
            if len(nb)!=1:return data,None
            prev,cur=cur,nb[0]
        if len(cyc)<3:return data,None
        done.update(cyc);loops.append(np.array([edge_points[e]for e in cyc]))
    if done!=set(adj):return data,None
    p=np.vstack(loops);L=float(sum(np.linalg.norm(np.roll(v,-1,axis=0)-v,axis=1).sum()for v in loops));simple,holes,area=polygon_data(loops)
    data.update({'source_measurement_qualified':True,'actual_simple_nonintersecting':simple,'loop_count':len(loops),'holes':holes,'width_x_mm':float(np.ptp(p[:,0])),'width_y_mm':float(np.ptp(p[:,1])),'raw_path_perimeter_mm':L,'parity_area_mm2':area,'actual_max_plane_residual_mm':max_plane,'actual_physical_crossing_edge_nodes':len(adj)})
    return data,{'xy':p,'offsets':np.r_[0,np.cumsum([len(v)for v in loops])]}
def main(arm):
    assert arm in ('A','B');subprocess.run(['sha256sum','-c','prospective-lock.sha256'],cwd=D,check=True)
    q=json.loads((D/'qualification.json').read_text());assert q['actual_all_source_pass'];out=[]
    for n,s in q['sources'].items():
        for y in s['owners']:
            owner=y['owner'];p=D/'private'/f'{n}-{owner}-source.npz';assert sha(p)==y['private_source_input_sha256'];z=np.load(p)
            for i,pl in enumerate(z['planes']):
                t=time.process_time();r,d=(measure_A(z['Q'],z['F'],pl) if arm=='A'else measure_B(z['Q'],z['F'],pl));cpu=time.process_time()-t
                q0={'source':n,'owner':owner,'plane_index':i,**r,'measurement_CPU_seconds':cpu}
                if d is not None:
                    p=D/'private'/f'{arm}-{n}-{owner}-{i}-measurement.npz';np.savez_compressed(p,**d);q0['private_result_sha256']=sha(p)
                out.append(q0)
    dump(D/f'candidate-{arm}.json',{'scope':'Actual known native source mesh and same fixed plane, no model or shape edit.','arm':arm,'measurement_count':len(out),'rows':out});print(arm,len(out),'qualified',sum(z['source_measurement_qualified']for z in out),flush=True)
if __name__=='__main__':main(sys.argv[1])
