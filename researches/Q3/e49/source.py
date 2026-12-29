"""Known actual native VRM0 reference head and hair geometry. No inferred or synthetic targets."""
from pathlib import Path
import os,hashlib,json,numpy as np
from posed_glb import PosedGLB
SOURCES={
 'Miry-imagine-anime':('noncommercial-reference/Miry-imagine-anime.vrm','efdfc7e11e26dbfb5ca21c6d2ffef9037a120b0f463b21b3f9cd7b7411579b23',3,(16,)),
 'Akari-Kira':('permissive-license-reference/Akari-Kira.vrm','a1e886307bcaa2753e0e2377eb06c7eeedf47a01a2d4198b25a098695e69c27c',3,(8,17)),
 'Pee-AvatarSample-A':('attribution-required-reference/Pee-AvatarSample-A.vrm','8fa54b3a91843e6d6085021acbd65ce0c2dd4b73598ed24af12357b436faf2fc',3,(11,12,13,14))}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def native(name):
 rel,h,face_mat,hair_mats=SOURCES[name];path=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])/rel;assert sha(path)==h
 m=PosedGLB(path);vrm=m.doc['extensions']['VRM'];s=vrm['secondaryAnimation'];head=next(b['node']for b in vrm['humanoid']['humanBones']if b['bone']=='head')
 gs=[(i,g)for i,g in enumerate(s['colliderGroups'])if g['node']==head];assert len(gs)==1 and len(gs[0][1]['colliders'])==1
 group,co=gs[0][0],gs[0][1]['colliders'][0];o=co['offset']
 # VRM0 collider offset local Z sign from official three-vrm v3.7.0 loader
 # https://github.com/pixiv/three-vrm/blob/v3.7.0/packages/three-vrm-springbone/src/VRMSpringBoneLoaderPlugin.ts#L1966-L1990
 v=np.array([o.get('x',0),o.get('y',0),-o.get('z',0)]);w=m.world()[head];R=w[:3,:3];assert np.max(abs(R.T@R-np.eye(3)))<1e-6 and np.linalg.det(R)>0
 c=R@v+w[:3,3];r=float(co['radius']);assert .02<r<.2
 sg=[g for g in s['boneGroups']if g.get('comment')=='Hair'];assert sg and all(group in g.get('colliderGroups',[])for g in sg)
 parts={p.name:p for p in m.parts()};faces=[];hair=[];foff=0;tris=[]
 for _,_,nm,p in m.surfaces():
    j=p.get('material')
    if j!=face_mat and j not in hair_mats:continue
    mt=m.doc['materials'][j].get('name','')
    assert (j==face_mat and '_Face_00_SKIN'in mt)or(j in hair_mats and '_HAIR'in mt)
    f=m.triangles(nm,p);part=parts[nm];assert np.array_equal(f,part.triangles)
    u,iv=np.unique(f,return_inverse=True);P=(part.points[u]-c)@R
    if j==face_mat:faces.append(P);tris.append(iv.reshape(-1,3)+foff);foff+=len(P)
    else:hair.append(P)
 assert len(faces)==1 and hair
 P,F,H=np.vstack(faces),np.vstack(tris),np.unique(np.vstack(hair),axis=0)
 assert np.isfinite(P).all()and np.isfinite(H).all()and np.min(np.linalg.norm(H,axis=1))>0
 return {'P':P,'F':F,'H':H,'native_radius_m':r,'hair_root_group_count':len(sg),'source_sha256':h,'face_surface_T':len(F),'hair_unique_exact_points':len(H),'P_sha256':arrsha(P),'F_sha256':arrsha(F),'H_sha256':arrsha(H)}
def actual_ray(d,points,faces):
    """Actual positive face intersections from fixed local origin, merge only coincident positions <=.001mm."""
    tri=points[faces];a=tri[:,0];e=tri[:,1]-a;f=tri[:,2]-a;p=np.cross(np.broadcast_to(d,e.shape),f);det=np.einsum('ij,ij->i',e,p)
    near=np.abs(det)>1e-12;inv=np.divide(1.,det,out=np.zeros_like(det),where=near);s=-a;q=np.cross(s,e);u=np.einsum('ij,ij->i',s,p)*inv;v=q@d*inv;t=np.einsum('ij,ij->i',f,q)*inv
    take=near&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(t>1e-8)
    raw=np.sort(t[take]);out=[]
    for z in raw:
        if not out or z-out[-1]>1e-6:out.append(float(z))
    return np.array(out)
def direction_cells(H,R):
    # Actual source hair vertex directions only (known query coordinates), no host surface or labels.
    r=np.linalg.norm(H,axis=1);d=H/r[:,None]
    ok=(r>=.65*R)&(r<=1.8*R)&(H[:,1]>=-.90*R)
    ids=np.flatnonzero(ok)
    azi=(np.degrees(np.arctan2(d[:,0],d[:,2]))+360)%360
    el=np.degrees(np.arcsin(np.clip(d[:,1],-1,1)))
    ia=np.minimum(35,(azi//10).astype(int));ie=np.clip(((el+90)//10).astype(int),0,17)
    cels={}
    for i in ids:
        cell=(int(ia[i]),int(ie[i]));a=np.radians(cell[0]*10+5);b=np.radians(cell[1]*10-85);cen=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
        score=float(cen@d[i])
        if cell not in cels or score>cels[cell][0]+1e-14:cels[cell]=(score,int(i))
    # Sorted fixed angular cells; parity assignment fixed independently of actual ray hits.
    return [{'cell':k,'source_hair_point_index':i,'unit':d[i],'hair_radius_m':r[i],'split':'train'if sum(k)%2==0 else'held'}for k,(_,i)in sorted(cels.items())],int(len(ids))
def select_maximin(rows,n):
    """Deterministic only angular support, no radial labels: largest dot-with +Z first, then maximin cosine distance."""
    u=np.array([r['unit']for r in rows]);assert len(u)>=n
    first=int(np.argmax(u[:,2]));used=[first]
    while len(used)<n:
        ds=np.max(u@u[used].T,axis=1);ds[used]=np.inf;used.append(int(np.argmin(ds)))
    return [rows[i]for i in used]
