import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.ndimage import binary_fill_holes
import cv2
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB,join
from base.qa.strict_crossing_gate import cross_exact
from base.qa.render_views import Camera,raster
D=Path(__file__).parent
# standalone helper import safe: existing previous script writes only study outputs if invoked; avoid it here
A=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb')); B=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_ROUND2_WORK}/candidate-v5.glb'))
a={p.name:p for p in A.parts()};b={p.name:p for p in B.parts()}
head=a['head/0'];body=a['skin.shared-body-field/0'];p=np.asarray(head.points,np.float32).astype(float);q=np.asarray(body.points,np.float32).astype(float)
z=cross_exact(p,head.triangles,q,body.triangles)
hf=p[head.triangles[z[:,0]]];bf=q[body.triangles[z[:,1]]]
# Witness extent of exact transverse pair triangles, not exact contact point location.
out={'strict_old_head_body_pairs':len(z),'head_contact_triangle_y_extent_m':[float(hf[:,:,1].min()),float(hf[:,:,1].max())],
     'body_contact_triangle_y_extent_m':[float(bf[:,:,1].min()),float(bf[:,:,1].max())],
     'old_shared_body_upper_y_levels':[],
     'old_hardware_scope':'Actual selected old head/body strict transverse pair witnesses; ranges are triangle vertex bounds, not exact geometric intersection points.'}
Q=np.unique(q.astype(np.float32),axis=0).astype(float)
for y in sorted(set(Q[:,1][Q[:,1]>=1.27].tolist())):
    qq=Q[Q[:,1]==y];out['old_shared_body_upper_y_levels'].append({'y_m':y,'V':len(qq),'XZ_extent_mm':(1000*(qq.max(0)-qq.min(0))[[0,2]]).tolist()})
# Aperture polygon footprint from actual boundary, native visible owner counts.
def ordered_loops(p):
    q,inv=np.unique(np.asarray(p.points,np.float32),axis=0,return_inverse=True);F=inv[p.triangles]
    d=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);e,n=np.unique(np.sort(d,axis=1),axis=0,return_counts=True);b={tuple(k)for k in e[n==1]};g={int(u):int(v)for u,v in d if tuple(sorted((u,v)))in b};s=set(g);loops=[]
    while s:
        x=min(s);start=x;row=[] 
        while True:
            s.remove(x);row.append(x);x=g[x]
            if x==start:break
        loops.append(q[row].astype(float))
    return [x for x in loops if abs(x[:,0].mean())>.03]
acq=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'))
for k,m,pp in [('prior',A,a),('V5',B,b)]:
    if k=='prior':
        sk='head/0';optic={'R':'eye.R/0','L':'eye.L/0'}; selected=[pp[x]for x in ['head/0','eye.R/0','eye.L/0','mouth/0']]
    else:
        sk='new-head.craniofacial-skin/0';optic={s:f'new-head.eye-optical-{s}/0'for s in ['R','L']};selected=[p for p in pp.values()if p.name.startswith('new-head.')]
    loops=ordered_loops(pp[sk]); loops={'R':min(loops,key=lambda z:z[:,0].mean()),'L':max(loops,key=lambda z:z[:,0].mean())}
    P,F,o=join(selected);lookup={p.name:i for i,p in enumerate(selected)};rows=[]
    for f in [0,45,70,90,138]:
        yaw=acq['yaw'][f];C=Camera([0,1.45,0],.38,float(yaw),0,(380,320));xyz=C(P)
        hit,bar,near=raster(xyz,F,C.size,np.array([not p.two_sided for p in selected])[o]);owner=np.full(hit.shape,-1,int);m=hit>=0;owner[m]=o[hit[m]]
        for s,loop in loops.items():
            xy=C(loop)[:,:2]
            # Pixel polygon coverage approximate by cv2 fill. Includes occluded areas;
            # this is owner occupancy of a geometric polygon, not actual visible material truth.
            mask=np.zeros(hit.shape,np.uint8);cv2.fillPoly(mask,[np.rint(xy-.5).astype(np.int32)],1);mask=mask.astype(bool)
            N=int(mask.sum())
            rows.append({'frame':f,'yaw':float(yaw),'side':s,'rim_projected_polygon_px':N,'optic_owner_pixels':int((mask&(owner==lookup[optic[s]])).sum()),'main_skin_owner_pixels':int((mask&(owner==lookup[sk])).sum()),'other_owned_pixels':int((mask&(owner>=0)&(owner!=lookup[optic[s]])&(owner!=lookup[sk])).sum()),'uncovered_pixels':int((mask&(owner<0)).sum())})
    out[k+'_aperture_raster']=rows
out['aperture_scope']='Actual native geometric rim polygon projection and nearest owner in supplied raster; includes occluded regions, approximate pixel mask, not geometric closure or true source semantic score.'
(D/'contact-and-neck-support.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if not k.endswith('raster')},indent=2))
