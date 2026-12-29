"""Source-only prospective observation coverage qualification, no held state or candidate."""
from source import *
import time,subprocess
from collections import Counter
def J(k):return json.load(open(D/k))
def adjacency(P,F):
 # Position identity only to avoid creating false graph breaks at split render rows; exact welded source rest.
 u,iv=np.unique(np.round(P,8),axis=0,return_inverse=True)
 w=iv[F];assert np.all(np.sort(w,axis=1)[:,1:]!=np.sort(w,axis=1)[:,:-1])
 raw=np.stack((w[:,[0,1]],w[:,[1,2]],w[:,[2,0]]),axis=1)
 edge=raw.reshape(-1,2);key=np.sort(edge,axis=1);ix=np.lexsort((key[:,1],key[:,0]));sort=key[ix];i=np.r_[0,np.flatnonzero(np.any(np.diff(sort,axis=0)!=0,axis=1))+1,len(sort)];cnt=np.diff(i);nodes=ix//3;bad=set();a=[[]for j in F]
 for lo,hi in zip(i[:-1],i[1:]):
    if hi-lo!=2:bad.update(nodes[lo:hi]);continue
    p,q=nodes[lo:hi];a[p].append(q);a[q].append(p)
 return w,a,np.asarray(sorted(bad),int),Counter(cnt.tolist())
def erode(valid,a,k):
 keep=valid.copy()
 for _ in range(k):
    bad=np.flatnonzero(~keep);fresh=keep.copy()
    for i in bad:fresh[a[i]]=False
    keep=fresh
 return keep
def run_pose(p,gar,axeslist,protected,c,path):
 path.mkdir(exist_ok=False,parents=True);M=len(p.triangles);N=len(gar);np.asarray(p.points[p.triangles],'<f8').tofile(path/'bodytri.bin');np.asarray(gar,'<f8').tofile(path/'gartri.bin');np.asarray(protected,'u1').tofile(path/'protected.bin')
 v=[M,N,len(axeslist),len(c['barycentricSamples']),c['gridBinsPerAxis'],c['requiredRayMarginMetres'],*axeslist.ravel(),*np.asarray(c['barycentricSamples']).ravel()];(path/'config.txt').write_text(' '.join(map(str,v))+'\n')
 t=time.monotonic();out=subprocess.check_output([str(D/'qualify'),str(path)],text=True).strip();dt=time.monotonic()-t
 ang=np.fromfile(path/'passed-direction-count.bin','<u2');scores=np.fromfile(path/'min-clearance.bin','<f8');witness=np.fromfile(path/'witness.bin','<i4').reshape(-1,3);counts=np.fromfile(path/'per-direction-survivors.bin','<u4');ok=(ang==len(axeslist))&~protected&(scores>=c['requiredRayMarginMetres'])
 assert len(ang)==M and len(scores)==M and len(counts)==len(axeslist) and int(ok.sum())==int(counts[-1]) and np.all(np.diff(counts.astype(int))<=0)
 return ok,scores,witness,{'actualNativeBodyT':M,'actualNamedOpaqueGarmentT':N,'actualBodyPosePHash':dh(p.points.astype('<f8')),'actualAllBodyTriangleHash':S(path/'bodytri.bin'),'actualOccluderTriangleHash':S(path/'gartri.bin'),'actualFaceQualifiedAllDirectionsCount':int(ok.sum()),'actualProgressiveSurvivorCountByDirection':counts.tolist(),'actualSampleRayQueryLog':out,'actualQualificationWallSeconds':dt,'actualPhysicalClearanceQualifiedMm':np.percentile(scores[ok]*1000,[0,5,50,95,100]).tolist()if ok.any()else[],'actualPrivateWitnessFiles':{f.name:S(f)for f in sorted(path.glob('*.bin'))}}
if __name__=='__main__':
 for line in (D/'qualification-lock.sha256').read_text().splitlines():
    h,p=line.split(maxsplit=1);assert S(D/p)==h
 c=cfg();g,z,raw=source();p=z[c['selectedBodyNode']];F=p.triangles;P=p.points;W,a,bad,inc=adjacency(P,F)
 protected=np.any(P[F,1]>=c['protectedRestYMetres'],axis=1);protected[bad]=True
 angles=camera_list(c);A=np.asarray([axes(*v)for v in angles]);assert len(A)==26;held=camera_list(c,False);assert not set((float(a),float(b))for a,b in angles)&set(held)
 O=D/'private-source-qualification';O.mkdir(exist_ok=False);records=[];allOK=[];allS=[]
 for ca in c['trainPoses']:
    zz=native(g,raw,c,ca);body=zz[c['selectedBodyNode']];assert np.array_equal(body.triangles,F)
    gar=np.concatenate([zz[n].points[zz[n].triangles]for n in c['sourceOccluderMainGarmentNodes']]);ok,s,w,r=run_pose(body,gar,A,protected,c,O/ca['id']);r['actualSourceDevPose']=ca;records.append(r);allOK.append(ok);allS.append(s);print(ca['id'],r['actualFaceQualifiedAllDirectionsCount'],r['actualQualificationWallSeconds'],flush=True)
 allOK=np.stack(allOK);allS=np.stack(allS)
 ea=erode(allOK[0],a,c['protectUnqualifiedFaceEdgeHaloRings']);eb=erode(np.all(allOK,axis=0),a,c['protectUnqualifiedFaceEdgeHaloRings']);assert np.all(~eb|ea)
 k=min(int(c['maximumRemovalFraction']*len(F)),int(ea.sum()),int(eb.sum()));accept=k>=c['minimumQualifiedFaceCountPerArm']
 # Qualification only: full source coverage arrays saved for later provenance. No selected candidate mask, no held source pose evaluated.
 np.savez_compressed(O/'source-qualification.npz',actualCoverage=allOK,actualClearance=allS,actualEligibleA=ea,actualEligibleB=eb,actualProtected=protected)
 rr={'scope':'Source-only actual native Willow opaque garment coverage, 26 finite directions and seven exact samples of each original body face. Known source geometry, no inference/no new geometry. True ray intersection against 13 named actual main opaque two-sided garment primitives. Conservative positive 2mm depth, originally exposed skin above rest1.32 protected, source nonmanifold/open incidence protected, two welded adjacent-edge halo rings. No candidate selection/export or held source accessed. A rest-only vs B min across actual4 known development poses, same count qualified by fixed rule. Not a continuous all-area/angle or all-motion occlusion guarantee.',
 'actualSourceSHA256':SH,'actualSourceTotalMeshes':len(raw),'actualSourceV':sum(len(x.points)for x in z.values()),'actualSourceT':sum(len(x.triangles)for x in z.values()),'actualSelectedNode':c['selectedBodyNode'],'actualSelectedMeshUniqueNode':True,'actualOriginalBodyT':len(F),'actualOriginalBodyRawV':len(P),'actualSourceWeldedV':len(np.unique(W)),'actualOriginalWeldedEdgeIncidence':dict(inc),'actualProtectedNativeFaceCount':int(protected.sum()),'actualOriginalNativeBodyPHash':dh(P.astype('<f8')),'actualOriginalNativeBodyIHash':dh(F.astype('<i8')),'actualActualNamedGarment':[{ 'node':n,'part':z[n].name,'T':len(z[n].triangles),'actualTwoSided':z[n].two_sided}for n in c['sourceOccluderMainGarmentNodes']], 'actualTrainingDirections':angles,'actualHeldDirectionsNoOverlap':True,'actualSourceDevelopment':records,'actualSourceRestAllDirectionsQualifiedBeforeHalo':int(allOK[0].sum()),'actualSourceAllFourPosesQualifiedBeforeHalo':int(allOK.all(0).sum()),'actualSourceRestAfterHaloEligible':int(ea.sum()),'actualSourceMultiAfterHaloEligible':int(eb.sum()),'actualMatchedRemovalCountFromLockedRule':k,'actualSourceQualificationPass':bool(accept),'actualSourcePrivateQualificationSHA256':S(O/'source-qualification.npz'),'actualQualificationLockSHA256':S(D/'qualification-lock.sha256')}
 (D/'qualification.json').write_text(json.dumps(rr,indent=2)+'\n');print(rr,flush=True)
