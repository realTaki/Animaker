"""Read-only actual old carrier protected topology and neck contact visibility census."""
import sys,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB,join
from base.qa.render_views import Camera,raster
from base.qa.strict_crossing_gate import cross_exact
D=Path(__file__).parent; A=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));B=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_ROUND2_WORK}/candidate-v5.glb'))
AP={p.name:p for p in A.parts()};BP={p.name:p for p in B.parts()}
def diag(p,old):
    q,inv=np.unique(np.asarray(p.points,np.float32),axis=0,return_inverse=True);q=q.astype(float);F=inv[p.triangles]
    Ed=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);E=np.sort(Ed,axis=1);e,n=np.unique(E,axis=0,return_counts=True);bound=np.unique(e[n==1])
    # 2 graph-wide vertex ring neighborhoods around all actual physical apertures.
    nbr=defaultdict(set)
    for u,v in e:
        nbr[int(u)].add(int(v));nbr[int(v)].add(int(u))
    ring=set(bound.tolist())
    for _ in range(2):ring|={j for i in ring for j in nbr[i]}
    band=np.any(np.isin(F,list(ring)),axis=1)
    cen=q[F].mean(1)
    # approximate native semantic protection masks, not hand-authored face labels
    ear=(abs(cen[:,0])>=.085)&(cen[:,1]>=1.36)&(cen[:,1]<=1.49)&(abs(cen[:,2])<=.055)
    neck=(cen[:,1]<1.350)&(abs(cen[:,0])<.055)&(cen[:,2]>-.070)&(cen[:,2]<.045)
    protected=band|ear|neck
    # Physically broad supported region where reduction might begin; this is a roster not a simplification test.
    broad=(cen[:,1]>=1.48)|(cen[:,2]<=.025)
    T=q[F];N=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30)
    faces=np.tile(np.arange(len(F)),3)
    order=np.lexsort((E[:,1],E[:,0]));ee=E[order];fs=faces[order];u,ix,nn=np.unique(ee,axis=0,return_index=True,return_counts=True);g=nn==2;pairs=np.stack([fs[ix[g]],fs[ix[g]+1]],axis=1);mid=q[u[g]].mean(1);ang=np.degrees(np.arccos(np.clip(np.sum(N[pairs[:,0]]*N[pairs[:,1]],axis=1),-1,1)));centroid_spacing=np.linalg.norm(T.mean(1)[pairs[:,0]]-T.mean(1)[pairs[:,1]],axis=1)
    free=~np.any(protected[pairs],axis=1)
    scopes={'forehead_front':(mid[:,1]>=1.48)&(mid[:,1]<1.56)&(mid[:,2]>.045)&(abs(mid[:,0])<.075),
        'orbital_cheek_front':(mid[:,1]>=1.390)&(mid[:,1]<1.475)&(mid[:,2]>.060)&(abs(mid[:,0])>.035)&(abs(mid[:,0])<.085),
        'lower_midface':(mid[:,1]>1.345)&(mid[:,1]<1.390)&(mid[:,2]>.055)&(abs(mid[:,0])<.045)}
    vals={}
    for k,m in scopes.items():
        z=m&free
        vals[k]={'eligible_edges':int(z.sum()),'excluded_edges':int((m&~free).sum()),'angle_p50_p95_max_deg':np.percentile(ang[z],[50,95,100]).tolist() if z.any() else None,'median_centroid_spacing_mm':float(np.median(centroid_spacing[z])*1000) if z.any()else None}
    return {'skin_T':len(F),'actual_boundary_two_ring_guard_T':int(band.sum()),'ear_ROI_T':int(ear.sum()),'neck_ROI_T':int(neck.sum()),'protected_union_T':int(protected.sum()),'unprotected_T':int((~protected).sum()),'unprotected_broad_scalp_back_T':int((~protected&broad).sum()),'same_region_unprotected_physical_dihedral':vals,'scope':'Selected actual old/current geometry, exact boundary vertex graph two rings then approximate ear/neck spatial ROIs. Not a semantic gold segmentation or measured decimation.'}
out={'prior':diag(AP['head/0'],True),'V5':diag(BP['new-head.craniofacial-skin/0'],False)}
head=AP['head/0']; body=AP['skin.shared-body-field/0']
z=cross_exact(np.asarray(head.points,np.float32).astype(float),head.triangles,np.asarray(body.points,np.float32).astype(float),body.triangles)
hfaces=np.unique(z[:,0]); bfaces=np.unique(z[:,1])
pa=[p for p in AP.values()if not p.name.startswith('hair.')]
P,F,owner=join(pa); offsets=np.r_[0,np.cumsum([len(p.triangles)for p in pa])];off={p.name:offsets[i]for i,p in enumerate(pa)};hi=hfaces+off[head.name];bi=bfaces+off[body.name]
a=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));chin=int(round(190-(1.61064-.273-1.45)*1000));rows=[]
for f in [0,45,70,90,138]:
    yaw=float(a['yaw'][f]);C=Camera([0,1.45,0],.38,yaw,0,(380,320));hit,bar,near=raster(C(P),F,C.size,np.array([not o.two_sided for o in pa])[owner])
    H=np.isin(hit,hi);B=np.isin(hit,bi)
    rows.append({'frame':f,'yaw':yaw,'head_contact_triangle_visible_pixels':int(H.sum()),'head_contact_triangle_visible_pixels_above_common_chin':int(H[:chin].sum()),'body_contact_triangle_visible_pixels':int(B.sum()),'body_contact_triangle_visible_pixels_above_common_chin':int(B[:chin].sum()),'distinct_head_contact_faces_frontmost':len(np.unique(hit[H])),'distinct_body_contact_faces_frontmost':len(np.unique(hit[B]))})
out['prior_head_body_strict_contact_visibility']={'strict_pairs':len(z),'distinct_head_faces':len(hfaces),'distinct_body_faces':len(bfaces),'common_source_ROI_chin_px':chin,'views':rows,'scope':'Actual frontmost triangle owner pixels for faces involved in strict transverse crossings. These are not exact visible segment intersection pixels or a guarantee of harm/occlusion. Preserve visible geometry when creating any seam.'}
# Budget only a rough accounting if all actual existing guards kept, not an optimized mesh
p0=out['prior'];out['rough_6000T_budget_accounting']={'target_total_head_T':6000,'old_optic_and_mouth_T':960,'old_protected_skin_T':p0['protected_union_T'],'remaining_for_unprotected_skin_T':6000-960-p0['protected_union_T'],'old_unprotected_skin_T':p0['unprotected_T'],'scope':'Arithmetic only; no decimator, no future physical or art gate passed; constraints may require more triangles.'}
(D/'protected-and-visibility.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
