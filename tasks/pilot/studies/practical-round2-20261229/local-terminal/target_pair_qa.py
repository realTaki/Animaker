"""Actual narrow paired native target-vs-all-remaining strict contact ID comparison.
Selected native part topology unchanged; every other native posed part exact.
No hidden allowance, no swept/copanar/continuous clearance claim."""
from pathlib import Path
import sys,json,hashlib,time,collections
import numpy as np
R=Path(sys.argv[1]);D=Path(__file__).parent;sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from strict_crossing_gate import exact,cross_exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();src=(Path(__import__('os').environ['ANIMAKE_PILOT_ROUND2_WORK'])/'stage/pilot-motion.glb');dst=D/'results/pilot-terminal-local.glb';e=json.loads((D/'results/terminal-edit-receipt.json').read_text());assert sha(src)==e['sourceSHA']and sha(dst)==e['candidateSHA']
G=PosedGLB(src);H=PosedGLB(dst);name=e['modifiedPhysicalPart'];start=time.monotonic()
states=[('Rest',None,0)]+[(f'Blink{t}','Blink',t)for t in [.25,.5,.75]]+[(f'Mouth{t}','MouthOpen',t)for t in [.25,.5,.75]]+[('HeadTurn0.5','HeadTurn',.5),('HeadTurn1.5','HeadTurn',1.5),('Motion0.5','NativeMotionStress',.5),('Motion1.5','NativeMotionStress',1.5)]
def contacts(p,host):
 P,F,o=join(host);tri=P[F];lo=p.points.min(0);hi=p.points.max(0);k=(tri.max(1)>=lo).all(1)&(tri.min(1)<=hi).all(1)
 q=cross_exact(p.points.astype(float),p.triangles,P.astype(float),F,selected_b=k)if k.any()else np.empty((0,2),int)
 # Actual triangle identity within the same named other primitive, no count-only net hiding.
 ends=np.r_[0,np.cumsum([len(a.triangles)for a in host])];out=set((int(i),host[int(o[j])].name,int(j-ends[int(o[j])]))for i,j in q)
 return out
def self_inter(p):
 P,iv=np.unique(p.points.astype(np.float32),axis=0,return_inverse=True);F=iv.reshape(-1)[p.triangles]
 return set(map(tuple,exact(P.astype(float),F,np.ones(len(F),bool))))
rows=[]
for label,clip,t in states:
 ap=G.parts(clip=clip,time=t)if clip else G.parts();bp=H.parts(clip=clip,time=t)if clip else H.parts();aa={a.name:a for a in ap};bb={a.name:a for a in bp};assert aa.keys()==bb.keys()
 a=aa[name];b=bb[name];ha=[q for q in ap if q.name!=name];hb=[q for q in bp if q.name!=name]
 assert len(ha)==len(hb) and np.array_equal(a.triangles,b.triangles)
 for p,q in zip(ha,hb):assert p.name==q.name and np.array_equal(p.points,q.points)and np.array_equal(p.triangles,q.triangles)
 A=contacts(a,ha);B=contacts(b,hb);sa=self_inter(a);sb=self_inter(b)
 disp=np.linalg.norm(a.points-b.points,axis=1)
 row={'state':label,'allOtherNativePosedPartsExact':len(ha),'targetNativeTriangleRosterSame':len(a.triangles),'oldStrictTargetCrossPairs':len(A),'newStrictTargetCrossPairs':len(B),'novelTargetCrossPairs':sorted(B-A),'lostTargetCrossPairs':sorted(A-B),'oldTargetSelfPairs':len(sa),'newTargetSelfPairs':len(sb),'novelSelfPairs':sorted(sb-sa),'changedNativePoseVertexCount':int((disp>1e-7).sum()),'maxActualPoseDisplacementM':float(disp.max())}
 rows.append(row);print(label,row,flush=True)
res={'sourceSHA':sha(src),'candidateSHA':sha(dst),'actualTargetStates':rows,'noNovelCrossAll11':all(not x['novelTargetCrossPairs']and not x['novelSelfPairs']for x in rows),'runtimeSecs':time.monotonic()-start,'scope':'direct actual strict target-vs-all other native part triangle IDs and target self, same actual state; no continuous swept/min-gap or coplanar proof'}
(D/'results/target-exact-pose-qa.json').write_text(json.dumps(res,indent=2)+'\n');print(res['noNovelCrossAll11'],sha(D/'results/target-exact-pose-qa.json'),res['runtimeSecs'])
