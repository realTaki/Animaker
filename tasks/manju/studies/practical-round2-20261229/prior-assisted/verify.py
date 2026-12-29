"""Actual direct standard GLB preservation and physical union review."""
from anatomical_fit import *
from strict_crossing_gate import exact,cross_exact
candidate=D/'candidate-prior-assisted.glb';C=PosedGLB(candidate);inp=PosedGLB(INPUT);assert sha(candidate)==json.loads((D/'candidate-freeze.json').read_text())['candidateSHA256']
def roster(m):return {n:(a,j,pr)for a,j,n,pr in m.surfaces()}
a,b=roster(inp),roster(C);assert a.keys()==b.keys();assert C.doc['animations']==inp.doc['animations'] and C.doc['skins']==inp.doc['skins'];assert C.file.bin[:len(inp.file.bin)]==inp.file.bin
for k in ('materials','textures','images','samplers','nodes','scenes'):assert C.doc[k]==inp.doc[k],k
stable=[];changed=[]
for n in a:
 pa=a[n][2];pb=b[n][2];assert pa['indices']==pb['indices'] and pa['material']==pb['material'];assert set(pa['attributes'])==set(pb['attributes']);diff=[]
 for k in pa['attributes']:
  eq=np.array_equal(inp.array(pa['attributes'][k]),C.array(pb['attributes'][k]));
  if not eq:assert k in ('POSITION','NORMAL')and n.startswith('new-head.');diff.append(k)
 for v,w in zip(pa.get('targets',[]),pb.get('targets',[])):
  assert v.keys()==w.keys()
  for k in v:
   if not np.array_equal(inp.array(v[k]),C.array(w[k])):assert k in('POSITION','NORMAL')and n.startswith('new-head.');diff.append('morph.'+k)
 if diff:changed.append({'name':n,'changedArrays':dict((x,diff.count(x))for x in set(diff))})
 else:stable.append(n)
# Direct actual PosedGLB native preservation all 31 states, all unchanged raw domains.
rows=[];clips=[(None,0)]+[(x['name'],t)for x in inp.doc['animations']for t in(.25,.5,.75)]
for clip,t in clips:
 aa={x.name:x for x in inp.parts(clip=clip,time=t)};bb={x.name:x for x in C.parts(clip=clip,time=t)};errs=[float(np.max(abs(aa[k].points-bb[k].points)))for k in stable];rows.append(dict(clip=clip,time=t,unchangedParts=len(stable),maxActualNativePositionDeltaM=max(errs)))
 assert max(errs)==0
# Actual combined anatomical skin+neck+body+optics welded at 0.1um, fixed exact geometry. Count strict crossings only.
def weld(m,clip=None):
 ps=[p for p in m.parts(clip=clip,time=.5)if p.name.startswith(('new-head.craniofacial','new-head.neck-','skin.shared-body-field','new-head.eye-optical'))];P,F,_=join(ps);Q,ii=np.unique(np.round(P,7),axis=0,return_inverse=True);F=ii.reshape(-1)[F];E=defaultdict(list)
 for t in F:
  for i,j in zip(t,np.roll(t,-1)):E[tuple(sorted((int(i),int(j))))].append((int(i),int(j)))
 tri=Q[F];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);return dict(V=len(Q),T=len(F),boundary=sum(len(v)==1 for v in E.values()),nonmanifold=sum(len(v)>2 for v in E.values()),sameDirection=sum(len(v)==2and v[0]==v[1]for v in E.values()),degenerate=int((area<1e-12).sum()),strict=len(exact(Q,F,np.ones(len(F),bool))))
physical=[]
for clip in [None,'Blink and return','EyeSmile and return','MouthOpen and return','Smile and return']:
 physical.append(dict(clip=clip,V5=weld(inp,clip),candidate=weld(C,clip)))
res={'inputSHA256':sha(INPUT),'candidateSHA256':sha(candidate),'stableRawPartCount':len(stable),'changedRawPartCount':len(changed),'actualChanged':changed,'unchangedRawParts':stable,'sameAllPrimitiveIndicesMaterialUVSkin':True,'sameAllNativeClipsJointBindingsNodesMaterialsTextures':True,'unchangedActualNativeStates':rows,'physicalAnatomicalWeld':physical,'seconds':time.monotonic()-T0}
(D/'direct-verification.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps({'stableParts':len(stable),'changedParts':len(changed),'physical':physical,'seconds':res['seconds']},indent=2))
