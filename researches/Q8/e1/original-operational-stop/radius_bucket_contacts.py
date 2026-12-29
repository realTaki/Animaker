"""Optional exact radius-bucket candidate enumeration on qualified raw F64 geometry.

Same original raw index adjacency and final conservative sphere/AABB filter as
strict_crossing_gate.candidates. The five deterministic radius classes only
tighten the conservative tree query. No physical weld, temporal test, geometry
mutation or default acceptance. See Q9/e64 and e67 source evidence.
"""
import numpy as np
from scipy.spatial import cKDTree
from strict_crossing_gate import penetrating


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def qualify_raw_f64(points, faces, selected):
    """Qualified actual already-posed raw index domain; no casting of coordinates."""
    p=np.asarray(points);f=np.asarray(faces);ch=np.asarray(selected)
    _require(p.dtype==np.dtype('float64') and p.ndim==2 and p.shape[1]==3 and len(p)>0
             and np.isfinite(p).all(),'Expected finite nonempty raw Float64 Nx3 points')
    _require(f.ndim==2 and f.shape[1]==3 and f.dtype.kind in 'iu' and len(f)>0
             and f.min()>=0 and f.max()<len(p),'Expected nonempty raw in-range integer Mx3 triangles')
    _require(ch.dtype.kind=='b' and ch.shape==(len(f),) and ch.any(),
             'Expected nonempty selected region in a boolean original face mask')
    # Do not normalize duplicate positions, change source ordering, or cast
    # Float32 points into a differently evaluated arithmetic domain.
    return p,f,ch


def _enumerate(p,f,ch):
    try:
        with np.errstate(over='raise',invalid='raise'):
            tri=p[f];cen=tri.mean(1);rad=np.linalg.norm(tri-cen[:,None],axis=2).max(1)
            _require(np.isfinite(cen).all() and np.isfinite(rad).all(),
                     'Unqualified numerical triangle center/radius')
            rmax=float(rad.max())
            _require(rmax>0,'All source triangle radii zero; not a qualified domain')
            edges=rmax*np.array([1/16,1/8,1/4,1/2,1],float)
            bucket=np.searchsorted(edges,rad,side='left')
            _require(bucket.min()>=0 and bucket.max()<=4,'Unqualified radius class assignment')
            trees=[];sizes=[];maxr=[]
            for b in range(5):
                ids=np.flatnonzero(bucket==b);sizes.append(len(ids))
                if not len(ids):
                    maxr.append(None);continue
                rb=float(rad[ids].max())
                _require(rb<=edges[b],'Radius class actual upper bound broken')
                trees.append((ids,cKDTree(cen[ids]),rb));maxr.append(rb)
            _require(sum(sizes)==len(rad),'Incomplete original triangle class partition')
            lo=tri.min(1);hi=tri.max(1);keys=set();raw=0;peak=0
            for ix in np.flatnonzero(ch):
                gg=[]
                for ids,tree,rb in trees:
                    local=np.asarray(tree.query_ball_point(cen[ix],float(rad[ix]+rb+1e-12)),dtype=int)
                    if local.size:
                        gg.append(ids[local])
                if not gg:
                    continue
                nb=np.concatenate(gg);raw+=nb.size;peak=max(peak,nb.size)
                # Exactly the existing final conservative and RAW adjacency
                # predicate: the shared original index exclusion is unchanged.
                keep=(nb!=ix)&(np.linalg.norm(cen[nb]-cen[ix],axis=1)<=rad[ix]+rad[nb]+1e-12)
                keep&=((hi[nb]>=lo[ix])&(lo[nb]<=hi[ix])).all(1);nb=nb[keep]
                if not nb.size:
                    continue
                touch=(f[nb,:,None]==f[ix][None,None,:]).any(axis=(1,2))
                for j in nb[~touch]:
                    keys.add((min(ix,int(j)),max(ix,int(j))))
            pairs=np.asarray(sorted(keys),dtype=int).reshape(-1,2)
            return pairs,{'originalFaceCount':len(f),'selectedOriginalFaceCount':int(ch.sum()),
                          'rawNeighborOccurrences':int(raw),'maxRawNeighborsSingleSelectedFace':int(peak),
                          'nonemptyTrees':len(trees),'classSizes':sizes,'actualClassMaxRadii':maxr,
                          'classUpperRadii':edges.tolist(),'conservativePairCount':len(pairs)}
    except FloatingPointError as e:
        raise ValueError('Unqualified numerical extent; exact native F64 arithmetic not supported') from e


def radius_bucket_candidates_with_receipt(points, faces, selected):
    """Optional original sorted raw face pairs and geometry-scope counts (no timing)."""
    p,f,ch=qualify_raw_f64(points,faces,selected)
    return _enumerate(p,f,ch)


def radius_bucket_candidates(points, faces, selected):
    """Return sorted unique original zero-based conservative face pairs."""
    return radius_bucket_candidates_with_receipt(points,faces,selected)[0]


def radius_bucket_exact_with_receipt(points, faces, selected):
    """Return conservative pairs, exact original strict pairs and enumeration counts.

    No timing or collision-free assertion: original strict predicate and its
    raw-index adjacency/contact definitions are unchanged.
    """
    p,f,ch=qualify_raw_f64(points,faces,selected)
    pairs,receipt=_enumerate(p,f,ch);t=p[f]
    try:
        with np.errstate(over='raise',invalid='raise'):
            a,b=t[pairs[:,0]],t[pairs[:,1]]
            crossed=penetrating(a,b)|penetrating(b,a)
            return pairs,pairs[crossed],receipt
    except FloatingPointError as e:
        raise ValueError('Unqualified numerical strict-predicate extent') from e


def radius_bucket_exact(points, faces, selected):
    """Same original strict directional penetrating test on optional exact candidates.

    The original raw indexed adjacency exclusions, tangent/coplanar omissions and
    sampled-pose limits remain. A zero result is not physical safety, a hidden
    adjacency audit, continuous contact or production acceptance.
    """
    return radius_bucket_exact_with_receipt(points,faces,selected)[1]
