import json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB,join
from base.qa.strict_crossing_gate import cross_exact,exact
D=Path(__file__).parent; OLD=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb')); V5=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_ROUND2_WORK}/candidate-v5.glb'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def weld(p,f):
    q,inv=np.unique(np.asarray(p,np.float32),axis=0,return_inverse=True); F=inv[f]; q=q.astype(float)
    E=np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1); ee,n=np.unique(E,axis=0,return_counts=True)
    return q,F,ee,n
def physical(parts):
    p,f,_=join(parts);q,F,e,n=weld(p,f)
    return {'physicalV':len(q),'T':len(F),'E':len(e),'euler':len(q)-len(e)+len(F),'boundary_edges':int((n==1).sum()),'nonmanifold_edges':int((n>2).sum()),'strict_pairs':len(exact(q,F,np.ones(len(F),bool)))}
def boundary(p,f):
    q,g,e,n=weld(p,f);return q[np.unique(e[n==1])].astype(np.float32)
def compare_rim(m,partA,partB,parts,surf):
    pa,pb=parts[partA],parts[partB]
    ba=boundary(pa.points,pa.triangles);bb=boundary(pb.points,pb.triangles)
    a_set={tuple(x) for x in ba};b_set={tuple(x) for x in bb};s=a_set&b_set
    # compare all exact physical position-matched native render rows, owner weights as sparse joint name map.
    def pmap(k):
        n,_,prim=surf[k];at=prim['attributes'];J=m.array(at['JOINTS_0']).astype(int);W=m.array(at['WEIGHTS_0'])
        names=m.doc['skins'][m.nodes[n]['skin']]['joints'];p=np.asarray(parts[k].points,np.float32);v={}
        for x,js,ws in zip(p,J,W):
            tup=tuple(int(j)for j,w in zip(js,ws)if w!=0)
            weights={m.nodes[names[j]]['name']:float(w) for j,w in zip(js,ws) if w!=0}
            if tuple(x) in s:v.setdefault(tuple(x),[]).append(weights)
        return v
    ma,mb=pmap(partA),pmap(partB)
    err=0;bad=0
    for x in s:
        for a in ma[x]:
            for b in mb[x]:
                e=max([abs(a.get(k,0)-b.get(k,0))for k in a.keys()|b.keys()]or[0]);err=max(err,e);bad+=e>1e-7
    return {'A':partA,'B':partB,'A_boundary_V':len(ba),'B_boundary_V':len(bb),'exact_shared_boundary_V':len(s),'weight_max_abs_delta':err,'render_duplicate_weight_comparisons_gt1e7':bad}
def triangles_normals_and_edges(p,f):
    q,F,e,n=weld(p,f);tri=q[F];N=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);ln=np.linalg.norm(N,axis=1);N=N/np.maximum(ln[:,None],1e-30)
    directed=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); edges=np.sort(directed,axis=1); faces=np.tile(np.arange(len(F)),3)
    order=np.lexsort((edges[:,1],edges[:,0]));es=edges[order];fs=faces[order];u,ix,cnt=np.unique(es,axis=0,return_index=True,return_counts=True)
    good=cnt==2;pair=np.stack([fs[ix[good]],fs[ix[good]+1]],axis=1);mid=q[u[good]].mean(1);ang=np.degrees(np.arccos(np.clip(np.sum(N[pair[:,0]]*N[pair[:,1]],axis=1),-1,1)))
    centdist=np.linalg.norm(tri.mean(1)[pair[:,0]]-tri.mean(1)[pair[:,1]],axis=1)
    return q,F,mid,ang,centdist
def smooth_regions(p,f):
    q,F,M,A,L=triangles_normals_and_edges(p,f)
    # Same metre thresholds, approximate regions, no semantic ground truth, exclude back/neck.
    areas={
        'forehead_front':(M[:,1]>=1.48)&(M[:,1]<1.56)&(M[:,2]>.045)&(abs(M[:,0])<.075),
        'orbital_cheek_front':(M[:,1]>=1.390)&(M[:,1]<1.475)&(M[:,2]>.060)&(abs(M[:,0])>.035)&(abs(M[:,0])<.085),
        'lower_midface':(M[:,1]>1.345)&(M[:,1]<1.390)&(M[:,2]>.055)&(abs(M[:,0])<.045),
        'all_head':np.ones(len(M),bool)}
    return {k:{'edges':int(z.sum()),'angle_p50_p95_max_deg':np.percentile(A[z],[50,95,100]).tolist(),'centroid_spacing_median_mm':float(np.median(L[z])*1000),'curvature_proxy_deg_per_mm_p50_p95':np.percentile(A[z]/np.maximum(L[z]*1000,1e-9),[50,95]).tolist()} for k,z in areas.items() if z.any()}
def model(path,typ):
    m=PosedGLB(path);parts={p.name:p for p in m.parts()};surf={n:(i,k,p) for i,k,n,p in m.surfaces()}
    if typ=='prior':
        combos=['head/0','eye.R/0','eye.L/0','mouth/0']
        checks=[('head/0',b)for b in combos[1:]]
        primary='head/0'
    else:
        combos=['new-head.craniofacial-skin/0','new-head.eye-optical-R/0','new-head.eye-optical-L/0','new-head.neck-true-seam/0','skin.shared-body-field/0']
        checks=[(combos[0],b)for b in combos[1:4]]+[(combos[3],combos[4])]
        primary=combos[0]
    rr=[compare_rim(m,a,b,parts,surf) for a,b in checks]
    if typ=='prior':
        contact=[(primary,b) for b in combos[1:]]+[(primary,'skin.shared-body-field/0')]
    else:
        contact=[(primary,b)for b in combos[1:]]+[(primary,'new-head.ear.L/0'),(primary,'new-head.ear.R/0'),(primary,'new-head.teeth.upper/0'),(primary,'new-head.tongue/0')]
    crossing=[]
    for a,b in contact:
        pa,pb=parts[a],parts[b]
        z=cross_exact(np.asarray(pa.points,np.float32).astype(float),pa.triangles,np.asarray(pb.points,np.float32).astype(float),pb.triangles)
        crossing.append({'a':a,'b':b,'strict_pairs':len(z)})
    return {'sha256':sha(path),'combined_weld':physical([parts[k]for k in combos]),'shared_rim_pairs':rr,'named_native_strict_pairs':crossing,'main_carrier_dihedral_regions':smooth_regions(parts[primary].points,parts[primary].triangles),'scope':'Raw actual world P promoted from Float32. Strict cross uses separate triangle ownership; exact-common edge coincidence is not called a strict transverse crossing. Topology weld uses physical exact tuples.'}
out={'prior':model(OLD,'prior'),'V5':model(V5,'V5')}
(D/'interfaces.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
