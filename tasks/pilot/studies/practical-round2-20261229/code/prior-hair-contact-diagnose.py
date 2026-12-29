"""Read-only exact native old source and new candidate diagnostics. Actual old rest
counts separate from new topology/host, no pair-count equivalence across remeshing."""
import runpy
globals().update(runpy.run_path(str(__import__('pathlib').Path(__file__).parent/'prior-hair-charts.py')))
from strict_crossing_gate import exact,cross_exact
from posed_glb import Part,join
st=time.monotonic();new_path=D/'stage/pilot-prior-assisted.glb';ng=PosedGLB(new_path);oldp=g.parts();newp=ng.parts()
receipt=json.loads((D/'stage/prior-assisted-receipt.json').read_text())
pairowner=np.zeros(n,int)-1
for j,(a,b) in enumerate(pairs):
 pairowner[a]=pairowner[b]=j
 for w in pairWalls[a]:pairowner[w['id']]=j
assert (pairowner>=0).all()
owner=pairowner[l[F[:,0]]]
sourceHair=Part('Hair/0',P,F)
def cross(A,B):
 pa,fa,oa=join(A);pb,fb,ob=join(B)
 lo=pa.min(0);hi=pa.max(0);nb=pb[fb];keep=(nb.max(1)>=lo).all(1)&(nb.min(1)<=hi).all(1)
 if not keep.any():return np.zeros((0,2),int),(pa,fa,oa,pb,fb,ob)
 v=cross_exact(pa,fa,pb,fb,selected_b=keep);return v,(pa,fa,oa,pb,fb,ob)
def summary(v,ownA,ownB):
 return {'rawPairs':len(v),'affectedTriangleA':len(np.unique(v[:,0])),'affectedTriangleB':len(np.unique(v[:,1])),'ownerPairCount':len(set((int(ownA[i]),int(ownB[j]))for i,j in v))}
# True native source old dense hair same rest. Exact source hair chart semantic owner grouping.
allPairs=exact(P.astype(float),F,np.ones(len(F),bool));inter=allPairs[owner[allPairs[:,0]]!=owner[allPairs[:,1]]];intra=allPairs[owner[allPairs[:,0]]==owner[allPairs[:,1]]]
ss={'hairInter':summary(inter,owner,owner),'hairIntra':summary(intra,owner,owner)}
print('DENSE',ss,flush=True)
oldhost=[p for p in oldp if p.name=='Face/0'];oldbody=[p for p in oldp if p.name.rsplit('/',1)[0]in ('Torso','Legs','Coat')]
for k,B in [('hairFace',oldhost),('hairBodyGarment',oldbody),('hairTemporalRoots',[p for p in oldp if p.name=='Temporal_roots/0'])]:
 v,dat=cross([sourceHair],B);ss[k]=summary(v,owner,dat[-1]);print('DENSE',k,ss[k],flush=True)
# Same exact candidate topology, old original native unseated source coordinates (diagnostic only, not a new export).
rec={x['name']:x for x in receipt['parts']};newHair=[p for p in newp if p.name.startswith('Hair.Prior.')];unseated=[]
for p in newHair:
 name=p.name.rsplit('/',1)[0];ids=np.asarray(rec[name]['nativeSourceSelectedIds'],int);assert len(ids)==len(p.points)
 unseated.append(Part(name,P[ids],p.triangles))
newhost=[x for x in newp if x.name.startswith(('Head ·','Ear.','Nose ·','Neck ·'))]
newbody=[x for x in newp if not x.name.startswith(('Hair.','Head','Ear','Nose','Neck','Optic','Eyebrow','Oral','Glove'))]
def pair_report(A,B):
 v,dat=cross(A,B);pa,fa,oa,pb,fb,ob=dat
 # Actual strict pair witnesses: store centroid of true penetrating edge intersections, not triangle centroid alone.
 def witness(X,Y):
  ee1=Y[:,1]-Y[:,0];ee2=Y[:,2]-Y[:,0];outs=[]
  for k in range(3):
   o=X[:,k];d=X[:,(k+1)%3]-o;h=np.cross(d,ee2);det=np.einsum('ij,ij->i',ee1,h);ok=abs(det)>1e-20
   inv=np.divide(1,det,out=np.zeros_like(det),where=ok);s=o-Y[:,0];u=inv*np.einsum('ij,ij->i',s,h);q=np.cross(s,ee1);vv=inv*np.einsum('ij,ij->i',d,q);t=inv*np.einsum('ij,ij->i',ee2,q)
   ok&=(u>1e-5)&(vv>1e-5)&(u+vv<1-1e-5)&(t>1e-5)&(t<1-1e-5);p=o+t[:,None]*d;p[~ok]=np.nan;outs.append(p)
  return outs
 if len(v):
  X=pa[fa[v[:,0]]];Y=pb[fb[v[:,1]]];w=np.nanmean(np.stack(witness(X,Y)+witness(Y,X)),axis=0)
  assert np.isfinite(w).all()
 else:w=np.empty((0,3))
 n=collections.Counter((A[int(oa[i])].name,B[int(ob[j])].name)for i,j in v)
 return {'summary':summary(v,oa,ob),'owners':[{'a':a,'b':b,'count':c}for (a,b),c in n.most_common()],'witnessWorld':w.tolist(),'pairs':v.tolist(),'aTriangleOwner':[A[int(oa[i])].name for i,j in v],'bTriangleOwner':[B[int(ob[j])].name for i,j in v]}
r={'denseNativeOldRest':ss,'reducedUnseatedOldHost':{},'reducedUnseatedNewHost':{},'priorAssistedNewRest':{},'newNativeMotionWitness':{}}
for label,A,H,body in [('reducedUnseatedOldHost',unseated,oldhost,oldbody),('reducedUnseatedNewHost',unseated,newhost,newbody),('priorAssistedNewRest',newHair,newhost,newbody)]:
 for key,B in [('head',H),('bodyGarment',body)]:
  r[label][key]=pair_report(A,B);print(label,key,r[label][key]['summary'],flush=True)
# Exact native new sample movement. These are the same advertised native clips as previous candidate.
for clip,t in [('HeadTurn',.5),('HeadTurn',1.5),('NativeMotionStress',.5),('NativeMotionStress',1.5)]:
 parts=ng.parts(clip=clip,time=t);aa=[x for x in parts if x.name.startswith('Hair.Prior.')];hh=[x for x in parts if x.name.startswith(('Head ·','Ear.','Nose ·','Neck ·'))];bb=[x for x in parts if x.name in {p.name for p in newbody}]
 label=f'{clip}/{t}';r['newNativeMotionWitness'][label]={}
 for key,B in [('head',hh),('bodyGarment',bb)]:
  r['newNativeMotionWitness'][label][key]=pair_report(aa,B);print(label,key,r['newNativeMotionWitness'][label][key]['summary'],flush=True)
r.update(sourceSHA=sha(s),candidateSHA=sha(new_path),seconds=time.monotonic()-st,scope='actual old dense original bind/rest with distinct old geometry; selected matching topology unseated old/new host diagnostic; native new actual four pose samples. No same triangle ID causal count across old dense remeshing. Actual strict witnesses from edge-triangle interior intersections.')
(D/'stage/prior-contact-diagnosis.json').write_text(json.dumps(r,indent=2))
print('DONE',r['seconds'],flush=True)
