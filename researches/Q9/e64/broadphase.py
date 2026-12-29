"""Lossless radius-bucket candidate enumeration, exact canonical filter, fixed one-thread per-face queries."""
import time,numpy as np
from scipy.spatial import cKDTree
from strict_crossing_gate import penetrating

def stamp():return time.process_time(),time.perf_counter()
def elapsed(st):return {'cpu_s':time.process_time()-st[0],'wall_s':time.perf_counter()-st[1]}

def timed_a(points,triangles,chosen):
    # Canonical strict_crossing_gate.candidates exact body with timing/counts only.
    start=stamp();tri=points[triangles];cen=tri.mean(1);rad=np.linalg.norm(tri-cen[:,None],axis=2).max(1);tree=cKDTree(cen)
    lo=tri.min(1);hi=tri.max(1);keys=set();rmax=float(rad.max());setup=elapsed(start);tick=stamp();raw=0;peak=0
    for ix in np.flatnonzero(chosen):
        nb=np.asarray(tree.query_ball_point(cen[ix],float(rad[ix]+rmax+1e-12)),dtype=int);raw+=nb.size;peak=max(peak,nb.size)
        if not nb.size:continue
        keep=(nb!=ix)&(np.linalg.norm(cen[nb]-cen[ix],axis=1)<=rad[ix]+rad[nb]+1e-12)
        keep&=((hi[nb]>=lo[ix])&(lo[nb]<=hi[ix])).all(1);nb=nb[keep]
        if not nb.size:continue
        touch=(triangles[nb,:,None]==triangles[ix][None,None,:]).any(axis=(1,2))
        for j in nb[~touch]:keys.add((min(ix,int(j)),max(ix,int(j))))
    pairs=np.asarray(sorted(keys),dtype=int).reshape(-1,2);query=elapsed(tick)
    return pairs,{'setup':setup,'query_filter_sort':query,'raw_query_neighbor_occurrences':int(raw),'max_raw_neighbors_single_selected_face':int(peak),'tree_count':1,'bucket_sizes':[len(rad)]}

def timed_b(points,triangles,chosen):
    start=stamp();tri=points[triangles];cen=tri.mean(1);rad=np.linalg.norm(tri-cen[:,None],axis=2).max(1);rmax=float(rad.max());assert rmax>0 and np.isfinite(rad).all()
    edges=rmax*np.array([1/16,1/8,1/4,1/2,1],float);bucket=np.searchsorted(edges,rad,side='left');assert bucket.min()>=0 and bucket.max()<=4
    trees=[];sizes=[];maxr=[]
    for b in range(5):
        ids=np.flatnonzero(bucket==b);sizes.append(len(ids))
        if not len(ids):maxr.append(None);continue
        rb=float(rad[ids].max());assert rb<=edges[b];trees.append((ids,cKDTree(cen[ids]),rb));maxr.append(rb*1000)
    assert sum(sizes)==len(rad);lo=tri.min(1);hi=tri.max(1);keys=set();setup=elapsed(start);tick=stamp();raw=0;peak=0
    for ix in np.flatnonzero(chosen):
        gg=[]
        for ids,tree,rb in trees:
            local=np.asarray(tree.query_ball_point(cen[ix],float(rad[ix]+rb+1e-12)),dtype=int)
            if local.size:gg.append(ids[local])
        if not gg:continue
        nb=np.concatenate(gg);raw+=nb.size;peak=max(peak,nb.size)
        # Exact original sphere/AABB/index rejection predicate, in same arithmetic.
        keep=(nb!=ix)&(np.linalg.norm(cen[nb]-cen[ix],axis=1)<=rad[ix]+rad[nb]+1e-12)
        keep&=((hi[nb]>=lo[ix])&(lo[nb]<=hi[ix])).all(1);nb=nb[keep]
        if not nb.size:continue
        touch=(triangles[nb,:,None]==triangles[ix][None,None,:]).any(axis=(1,2))
        for j in nb[~touch]:keys.add((min(ix,int(j)),max(ix,int(j))))
    pairs=np.asarray(sorted(keys),dtype=int).reshape(-1,2);query=elapsed(tick)
    return pairs,{'setup':setup,'query_filter_sort':query,'raw_query_neighbor_occurrences':int(raw),'max_raw_neighbors_single_selected_face':int(peak),'tree_count':len(trees),'bucket_sizes':sizes,'bucket_actual_rmax_mm':maxr,'bucket_upper_edges_mm':(edges*1000).tolist()}

def strict(points,triangles,pairs):
    tick=stamp();t=points[triangles];A,B=t[pairs[:,0]],t[pairs[:,1]];cross=penetrating(A,B)|penetrating(B,A);out=pairs[cross];return out,elapsed(tick)
