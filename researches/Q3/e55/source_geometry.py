"""Actual authorized original native source geometry and fixed PCA plane custody."""
import os,json,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from posed_glb import PosedGLB
SOURCES={'Akane':('AKANE_SOURCE','68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409',(1,),(9,10,11,12,13,14)),
'Carlotta':('CARLOTTA_SOURCE','cfe44a45f37cbd96566819e8d950da501fbcaf60145893d743b4bc34964acf76',(19,20),(7,8))}
FRACTIONS=np.linspace(.12,.88,7)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def source(name):
    env,h,mats,keep=SOURCES[name];p=Path(os.environ[env]);assert sha(p)==h;m=PosedGLB(p);parts={x.name:x for x in m.parts()};P=[];W=[];F=[];off=0
    for _,_,nm,r in m.surfaces():
        if r['material']not in mats:continue
        f=m.triangles(nm,r);u,iv=np.unique(f,return_inverse=True);P.append(m.array(r['attributes']['POSITION'])[u]);W.append(parts[nm].points[u]);F.append(iv.reshape(-1,3)+off);off+=len(u)
    P,W,F=np.vstack(P),np.vstack(W),np.vstack(F);V,ii,iv=np.unique(P,axis=0,return_index=True,return_inverse=True);world=W[ii];delta=float(np.max(np.abs(W-world[iv])));G=iv[F]
    ed=np.vstack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);nn,l=connected_components(coo_matrix((np.ones(len(ed),'u1'),tuple(ed.T)),shape=(len(V),len(V))).tocsr(),directed=False);sizes=np.bincount(l[G[:,0]]);order=sorted(range(nn),key=lambda k:(-int(sizes[k]),float(V[l==k,0].mean()),k));lab=np.empty(nn,int);lab[order]=np.arange(1,nn+1);lab=lab[l];out={}
    assert nn==(23 if name=='Akane' else 14)
    for k in keep:
        src_faces=np.flatnonzero(lab[G[:,0]]==k);f=G[src_faces];u,v=np.unique(f,return_inverse=True);ff=v.reshape(-1,3);P0=world[u]*1000;p=P0-P0.mean(0)
        _,s,b=np.linalg.svd(p,full_matrices=False)
        # Sign canonical coordinate representation; symmetric plane roster fixed.
        z=b[0].copy();z*=np.sign(z[np.argmax(abs(z))]);x=b[1].copy();x*=np.sign(x[np.argmax(abs(x))]);y=np.cross(z,x);frame=np.column_stack([x,y,z]);assert abs(np.linalg.det(frame)-1)<1e-12
        Q=p@frame;zs=Q[:,2];planes=zs.min()+FRACTIONS*np.ptp(zs)
        edges=np.vstack([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]);e,inv,c=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True);ori=np.where(edges[:,0]<edges[:,1],1,-1);ori0=np.bincount(inv,weights=ori,minlength=len(e))
        closed=bool(np.all(c==2)and len(u)-len(e)+len(ff)==2)
        tr=Q[ff];area=np.linalg.norm(np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0]),axis=1)*.5
        out[k]={'Q':Q,'F':ff,'planes':planes,'source_face_ids':src_faces,'source_physical_ids':u,'source_world_position_sha256':arsha(P0),'actual_T':len(ff),'native_physical_V':len(u),'native_closed_Euler2':closed,'native_orientation_consistent':bool(np.all(ori0==0)),'min_face_area_mm2':float(area.min()),'PCA_span_mm':float(np.ptp(zs)),'PCA_elongation':float(s[0]/s[1])}
    return out,{'source_sha256':h,'native_owners':nn,'original_material_triangles':len(F),'source_native_duplicate_rest_max_m':delta}
