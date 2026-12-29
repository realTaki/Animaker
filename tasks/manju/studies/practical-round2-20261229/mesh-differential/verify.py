"""Actual direct standard GLB preservation and physical union review."""
from pathlib import Path
import sys
D=Path(__file__).parent;B=D.parent;sys.path.insert(0,str(B/'prior-assisted'));import anatomical_fit as prev
from anatomical_fit import np, defaultdict, PosedGLB, join, time, sha, T0, json
INPUT=B/'candidate-v5.glb'
from strict_crossing_gate import exact,cross_exact
candidate=D/'candidate-mesh-differential.glb';C=PosedGLB(candidate);inp=PosedGLB(INPUT);assert sha(candidate)==json.loads((D/'candidate-freeze.json').read_text())['candidateSHA256']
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
 tri=Q[F];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);return dict(V=len(Q),T=len(F),boundary=sum(len(v)==1 for v in E.values()),nonmanifold=sum(len(v)>2 for v in E.values()),sameDirection=sum(len(v)==2 and v[0]==v[1]for v in E.values()),degenerate=int((area<1e-12).sum()),strict=len(exact(Q,F,np.ones(len(F),bool))))
physical=[]
for clip in [None,'Blink and return','EyeSmile and return','MouthOpen and return','Smile and return']:
 physical.append(dict(clip=clip,V5=weld(inp,clip),candidate=weld(C,clip)))
# Exact native eye/skin rebind and actual liner supports across original native endpoints.
pr=next(p for _,_,n,p in C.surfaces()if n=='new-head.craniofacial-skin/0');rawP=C.array(pr['attributes']['POSITION']);rawI=C.array(pr['indices']).reshape(-1,3);skinPs=np.stack([rawP]+[rawP+C.array(t['POSITION'])for t in pr['targets']]);oldPr=next(p for _,_,n,p in inp.surfaces()if n=='new-head.craniofacial-skin/0');orig=inp.array(oldPr['attributes']['POSITION']);data=np.load(D/'preflight-private.npz');rimLiner=[]
for side in ('R','L'):
 op=next(p for _,_,n,p in C.surfaces()if n=='new-head.eye-optical-'+side+'/0');p=C.array(op['attributes']['POSITION']);o0=next(p for _,_,n,p in inp.surfaces()if n=='new-head.eye-optical-'+side+'/0');r0=inp.array(o0['attributes']['POSITION'])[:24];ids=np.array([np.flatnonzero((orig==v).all(1))[0]for v in r0]);eyes=np.stack([p]+[p+C.array(t['POSITION'])for t in op['targets']])[:,:24];err=float(np.max(abs(eyes-skinPs[:,ids])));assert err<1e-7
 li=next(p for _,_,n,p in C.surfaces()if n=='new-head.upper-eyeliner-'+side+'/0');P=C.array(li['attributes']['POSITION']);Ps=np.stack([P]+[P+C.array(t['POSITION'])for t in li['targets']]);parent=data['liner_parent_'+side];bary=data['liner_bary_'+side];pred=np.einsum('ni,mnij->mnj',bary,skinPs[:,rawI[parent]]);pred[:,:,2]+=.00048;el=float(np.max(abs(pred-Ps)));assert el<2e-6;rimLiner.append({'side':side,'nativeRestSixMorphSharedRimMaxErrorM':err,'nativeRestSixMorphActualLinerHostMaxErrorM':el})
res={'actualSharedRimAndLiner':rimLiner,'inputSHA256':sha(INPUT),'candidateSHA256':sha(candidate),'stableRawPartCount':len(stable),'changedRawPartCount':len(changed),'actualChanged':changed,'unchangedRawParts':stable,'sameAllPrimitiveIndicesMaterialUVSkin':True,'sameAllNativeClipsJointBindingsNodesMaterialsTextures':True,'unchangedActualNativeStates':rows,'physicalAnatomicalWeld':physical,'seconds':time.monotonic()-T0}
(D/'direct-verification.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps({'stableParts':len(stable),'changedParts':len(changed),'physical':physical,'seconds':res['seconds']},indent=2))
