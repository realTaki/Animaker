"""Read-only actual native GLB, preservation, and shared interface audit."""
import json,hashlib,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join,Part
from strict_crossing_gate import exact,cross_exact
D=Path(__file__).parent
paths=dict(source=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb')),prior=D/'candidate-v4.glb',beforeHair=D/'head-body-v6-neckline.glb',final=D/'candidate-v5.glb')
M={k:PosedGLB(v)for k,v in paths.items()};a=M['source'];b=M['final'];c=M['prior'];d=M['beforeHair']
def roster(m):return {n:pr for _,_,n,pr in m.surfaces()}
def cat(n):return 'hair'if n.startswith(('new-hair.','hair.'))else 'head'if n.startswith('new-head.')or n.split('/')[0]in('head','eye.L','eye.R','mouth')else'body'
def arrays(m,pr):return dict(**{k:m.array(v)for k,v in pr['attributes'].items()},I=m.array(pr['indices']))
def same(u,v):return u.shape==v.shape and np.array_equal(u,v)
def changed(m1,m2,n):
 p,q=arrays(m1,roster(m1)[n]),arrays(m2,roster(m2)[n]);return sorted(k for k in set(p)|set(q)if k not in p or k not in q or not same(p[k],q[k]))
assert all(roster(d)[k]==roster(b)[k]for k in roster(d));assert b.file.bin[:len(d.file.bin)]==d.file.bin
sourceBody={n:changed(a,b,n)for n in roster(a).keys()&roster(b).keys() if cat(n)=='body'}
sourceBodyDivergence={k:v for k,v in sourceBody.items()if v}
assert all(k in {'POSITION','NORMAL','I','COLOR_0'}for v in sourceBody.values()for k in v)
oldClips=b.doc['animations'][:len(a.doc['animations'])];assert oldClips==a.doc['animations'];assert b.doc['skins']==a.doc['skins']
parts={x.name:x for x in b.parts()};oldp={x.name:x for x in c.parts()}
common={n:changed(c,b,n)for n in roster(c).keys()&roster(b).keys()}
# Weld actual geometric skin/connector/optical shared rim, using approximate 0.1um tolerance consistent with qa.py; closed full volume only if all rings prove welded.
def seam_audit(clip=None):
 p=[x for x in b.parts(clip=clip,time=.5) if x.name.startswith(('new-head.craniofacial','new-head.neck-','skin.shared-body-field','new-head.eye-optical'))]
 pp,ff,_=join(p);Q,ii=np.unique(np.round(pp,7),axis=0,return_inverse=True);f=ii.reshape(-1)[ff];edge=defaultdict(list)
 for tri in f:
  for i,j in zip(tri,np.roll(tri,-1)):edge[tuple(sorted((int(i),int(j))))].append((int(i),int(j)))
 z=Q[f];area=np.linalg.norm(np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]),axis=1)
 return dict(V=len(Q),T=len(f),boundary=sum(len(v)==1 for v in edge.values()),nonmanifold=sum(len(v)>2 for v in edge.values()),sameDirection=sum(len(v)==2 and v[0]==v[1]for v in edge.values()),degenerate=int((area<1e-12).sum()),strictSelf=len(exact(Q,f,np.ones(len(f),bool))))
# Same-native samples of untouched body meshes compare exact posed P. Actual garment POSITION correction is deliberately excluded, indices/weights remain original.
bodyPose=[]
for clip in [None]+[x['name']for x in a.doc['animations']]:
 x={p.name:p for p in a.parts(clip=clip,time=.5)};y={p.name:p for p in b.parts(clip=clip,time=.5)};names=[n for n in sourceBody if 'POSITION'not in sourceBody[n]]
 bodyPose.append(dict(clip=clip,parts=len(names),maxNativePosePositionDeltaM=max(float(np.max(np.abs(x[k].points-y[k].points)))for k in names)))
# Exact hair rail shared positions and owner weights at sampled native poses.
hair=[x for x in parts.values()if cat(x.name)=='hair'];groups=defaultdict(list)
for p in hair:
 for j,x in enumerate(p.points):groups[tuple(np.round(x,7))].append((p.name,j))
shared=[v for v in groups.values()if len(set(n for n,_ in v))>1];
hairPose=[]
for clip in [None]+[x['name']for x in a.doc['animations']]:
 q={p.name:p.points for p in b.parts(clip=clip,time=.5)if cat(p.name)=='hair'}
 dist=[np.max(np.linalg.norm(np.array([q[n][j]for n,j in group])-q[group[0][0]][group[0][1]],axis=1))for group in shared]
 hairPose.append(dict(clip=clip,coincidentInterLockPositionGroups=len(shared),maxSeparationM=float(max(dist,default=0))))
# Contact identity comparison within actual stable P/I per-part domains only. Native changed topology is not source triangle remap.
q4=json.loads((D/'candidate-v4-qa.json').read_text());q5=json.loads((D/'candidate-v5-qa.json').read_text())
def pairsets(r):return {(v['A'],v['B']):{tuple(t)for t in v['pairs']}for li in r['restCrossings'].values()for v in li}
s4,s5=pairsets(q4),pairsets(q5);stable={n for n,v in common.items()if not any(k in v for k in('POSITION','I'))};pairSafe={pair for pair in s4.keys()|s5.keys()if set(pair)<=stable}
comp={}
for fam in ('head×hair','body×hair','head×body','head×head','hair×hair'):
 x={(v['A'],v['B']):{tuple(t)for t in v['pairs']}for v in q4['restCrossings'][fam]};y={(v['A'],v['B']):{tuple(t)for t in v['pairs']}for v in q5['restCrossings'][fam]};
 sameID=[k for k in x.keys()|y.keys() if k in pairSafe]
 comp[fam]=dict(V4=sum(map(len,x.values())),V5=sum(map(len,y.values())),newNamedPartPairs=[list(k)for k in sorted(y.keys()-x.keys())],removedNamedPartPairs=[list(k)for k in sorted(x.keys()-y.keys())],stablePhysicalIDsRetained=sum(len(x.get(k,set())&y.get(k,set()))for k in sameID),stablePhysicalIDsNew=sum(len(y.get(k,set())-x.get(k,set()))for k in sameID),stablePhysicalIDsRemoved=sum(len(x.get(k,set())-y.get(k,set()))for k in sameID),changedDomainV5PairOccurrences=sum(len(v)for k,v in y.items()if k not in pairSafe))
res={'inputsSHA256':{k:hashlib.sha256(v.read_bytes()).hexdigest()for k,v in paths.items()},'categoryTriangles':{k:sum(len(p.triangles)for n,p in parts.items()if cat(n)==k)for k in ('head','body','hair')},'perPartTriangles':{n:len(p.triangles)for n,p in parts.items()},'sourceBodyPartCount':len(sourceBody),'sourceBodyChangedAttributes':sourceBodyDivergence,'sourceSkinAnd4NativeClipsExact':True,'finalHeadBodyBINPrefixAndDescriptorsExact':True,'priorV4MeshesWithStableRawPI':len(stable),'priorV4MeshesChangedRawP_I':[n for n,v in common.items()if 'POSITION'in v or'I'in v], 'nativeBodyPosePreservation':bodyPose,'interLockSharedNativePosePositionWitness':hairPose,'physicalUnionWithActualEyeApertures':[{**seam_audit(clip),'clip':clip}for clip in [None,'Blink and return','EyeSmile and return','MouthOpen and return','Smile and return']], 'V4toV5RestContactIdentity':comp,'scope':'Exact unchanged raw P/I domains permit pair identity; altered domains compared only named-part occurrence counts. Weld 0.1um coordinate policy; no coplanar/proximity/swept proof. Actual native clip peaks only for combined physical weld.'}
(D/'final-verification.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps({k:v for k,v in res.items()if k not in('perPartTriangles','V4toV5RestContactIdentity')},indent=2))
