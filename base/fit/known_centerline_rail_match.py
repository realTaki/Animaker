"""Optional measured known-C 3D rail correspondence from Q3/e45.

Finite independent normalized-arclength measured rails and known dense C.
Same fixed observed-data local root/monotonic criterion as native study.
No inferred source geometry, image input, mesh/surface, or default behavior.
"""
import numpy as np

OBSERVED_RAIL_SAMPLES=1001
LOCAL_WINDOW=0.15
PLANE_ZERO_M=1e-10
STATION_DEDUP=1e-8


def _require(ok,msg):
    if not ok:raise ValueError(msg)


def _points(points,minimum):
    p=np.asarray(points)
    _require(p.dtype==np.dtype('float64') and p.ndim==2 and p.shape[1]==3 and
             len(p)>=minimum and np.isfinite(p).all(),'Expected finite explicit Float64 ordered 3D measured points')
    return p


def normalized_measured_arc(points):
    """Exact observed polyline arclength in source metres; reject coincident rows."""
    p=_points(points,2)
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            x=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            _require(np.isfinite(x).all() and x[-1]>0 and np.min(np.diff(x))>1e-10,
                     'Measured polyline has nonpositive, coincident or unqualified segments')
            return x/x[-1],float(x[-1])
    except FloatingPointError as e:raise ValueError('Unqualified measured polyline numerical scale')from e


def resample_observed_rail(points):
    """Independent 1001-sample interpolation along one actual measured rail."""
    p=_points(points,2);t,L=normalized_measured_arc(p)
    return np.column_stack([np.interp(np.linspace(0,1,OBSERVED_RAIL_SAMPLES),t,p[:,j])for j in range(3)]),L


def _interp(p,s):
    # Identical arithmetic to the original matched actual sample representation.
    return np.column_stack([np.interp(np.atleast_1d(s),np.linspace(0,1,len(p)),p[:,j])for j in range(3)])


def finite_local_plane_roots(signed,station):
    """Return sorted local root stations, global root count, local flat ambiguity.

    Signed distances in metres of the supplied measured finite observed rail to
    the query plane. Roots outside the explicit +/-0.15 local arc window are
    diagnostic only, never selected as an alternate branch.
    """
    z=np.asarray(signed)
    _require(z.dtype==np.dtype('float64') and z.shape==(OBSERVED_RAIL_SAMPLES,) and np.isfinite(z).all(),
             'Expected finite Float64 signed distances for exactly 1001 measured samples')
    _require(type(station) in (float,int,np.float64) and np.isfinite(station) and 0<=station<=1,
             'Expected finite normalized query station in [0,1]')
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            ss=np.linspace(0,1,len(z));zero=abs(z)<=PLANE_ZERO_M
            lo,hi=max(0.,station-LOCAL_WINDOW),min(1.,station+LOCAL_WINDOW)
            flat=zero[:-1]&zero[1:]
            local_flat=bool(np.any(flat&(ss[1:]>=lo)&(ss[:-1]<=hi)))
            a,b=z[:-1],z[1:]
            ii=np.flatnonzero((a*b<0)&~zero[:-1]&~zero[1:])
            roots_between=ss[ii]+(ss[ii+1]-ss[ii])*(-a[ii]/(b[ii]-a[ii]))
            roots=np.sort(np.r_[ss[zero],roots_between])
            roots=roots[np.r_[True,np.diff(roots)>STATION_DEDUP]] if len(roots) else roots
            local=roots[(roots>=lo-STATION_DEDUP)&(roots<=hi+STATION_DEDUP)]
            return local,len(roots),local_flat
    except FloatingPointError as e:raise ValueError('Unqualified finite-plane numerical scale')from e


def _known(C,t,rails):
    C=_points(C,24);t=np.asarray(t);rails=np.asarray(rails)
    _require(t.dtype==np.dtype('float64') and t.shape==(len(C),) and np.isfinite(t).all() and
             t[0]==0 and abs(t[-1]-1)<=1e-12 and np.min(np.diff(t))>0,
             'Expected explicit finite increasing normalized measured centerline stations')
    arc,_=normalized_measured_arc(C)
    _require(np.allclose(t,arc,rtol=0,atol=1e-12),'Supplied stations do not represent measured C normalized arclength')
    _require(rails.dtype==np.dtype('float64') and rails.shape==(2,OBSERVED_RAIL_SAMPLES,3)
             and np.isfinite(rails).all(),'Expected two finite Float64 1001-point independently arclength-resampled 3D rails')
    for p in rails:normalized_measured_arc(p)
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            T=np.gradient(C,t,axis=0,edge_order=2);n=np.linalg.norm(T,axis=1)
            _require(np.isfinite(n).all() and min(n)>1e-8,'Unqualified measured C tangent at a station')
            T/=n[:,None]
            rows=np.arange(2,len(t)-2,dtype=int);tr=t[rows];center=C[rows];tan=T[rows]
            a=np.stack([_interp(p,tr)for p in rails],axis=1)
            return rows,tr,center,tan,a,rails
    except FloatingPointError as e:raise ValueError('Unqualified measured guide numerical scale')from e


def match_known_centerline_rails(C,t,rails):
    """Return original A/B pairing arrays, support and conditional qualification.

    Both receive the very same known dense C and two independent observed
    3D rail polylines. B solves only finite local normal-plane matching, with
    explicit unknown (False and NaN) for no/multiple/flat local root on either
    rail; if the sequence of joint-supported rows is not monotonic relative
    to the exact endpoint anchors, abstain for the entire B chart.

    Original e45 observable discrimination thresholds are reported separately
    from local mathematical support, not used as a generalized shape verdict.
    """
    rows,tr,center,tan,a,rails=_known(C,t,rails)
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            ax=np.einsum('nki,ni->nk',a-center[:,None],tan)
            width=np.linalg.norm(a[:,0]-a[:,1],axis=1)
            root_s=np.full((len(rows),2),np.nan);local_n=np.zeros((len(rows),2),int)
            global_n=local_n.copy();flat=np.zeros((len(rows),2),bool)
            for j in range(len(rows)):
                for k,p in enumerate(rails):
                    local,gn,lf=finite_local_plane_roots((p-center[j])@tan[j],float(tr[j]))
                    local_n[j,k]=len(local);global_n[j,k]=gn;flat[j,k]=lf
                    if len(local)==1 and not lf:root_s[j,k]=local[0]
            valid=np.isfinite(root_s).all(1);s=root_s[valid]
            mono=bool(len(s) and np.all(np.diff(np.vstack([np.zeros((1,2)),s,np.ones((1,2))]),axis=0)>STATION_DEDUP))
            summary={'interior_queries':len(rows),'input_arc_axial_rms_mm':float(np.sqrt(np.mean(ax**2))*1000),
                     'input_arc_chord_width_median_mm':float(np.median(width)*1000),
                     'joint_unique_local_count':int(valid.sum()),'joint_unique_local_fraction':float(valid.mean()),
                     'joint_monotonic_order_supported':mono,'individual_local_no_root':int((local_n==0).sum()),
                     'individual_local_multiple_roots':int((local_n>1).sum()),'individual_local_flat_ambiguous':int(flat.sum()),
                     'individual_global_multiple_roots':int((global_n>1).sum())}
            gates={'arc_axial_rms_ge2mm':summary['input_arc_axial_rms_mm']>=2,
                   'input_chord_median_ge4mm':summary['input_arc_chord_width_median_mm']>=4,
                   'joint_unique_local_ge80pct':summary['joint_unique_local_fraction']>=.8,'joint_order_supported':mono}
            local_valid=valid.copy()
            if not mono:valid[:]=False
            xyz=np.full((len(rows),2,3),np.nan);root_s[~valid]=np.nan
            for k,p in enumerate(rails):xyz[valid,k]=_interp(p,root_s[valid,k])
            _require(np.isfinite(xyz[valid]).all() and np.isnan(xyz[~valid]).all() and
                     np.isnan(root_s[~valid]).all(),'Invalid explicit supported/unknown correspondence output')
            anchors=rails[:,[0,-1]].transpose(1,0,2).copy()
            A={'rows':rows.copy(),'valid':np.ones(len(rows),bool),'s':np.column_stack([tr,tr]),
               'xyz':a,'endpoints':anchors.copy()}
            B={'rows':rows.copy(),'valid':valid,'s':root_s,'xyz':xyz,'endpoints':anchors.copy()}
            return {'A':A,'B':B,'support':summary,'original_observation_qualification':{**summary,'gates':gates,'passed':all(gates.values())},
                    'local_root_count':local_n,'global_root_count':global_n,'local_flat_ambiguous':flat,
                    'joint_unique_local_before_order_guard':local_valid,'post_order_guard_valid_count':int(valid.sum())}
    except FloatingPointError as e:raise ValueError('Unqualified measured correspondence numerical scale')from e
