"""Actual posed GLB geometric QA, source-safe scalar and named pair IDs.
Strict noncoplanar crossing predicate; not swept, coplanar or proximity proof."""
from pathlib import Path
import sys,json,time,hashlib,itertools
import numpy as np
from collections import Counter,defaultdict
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'))
sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB,join,Part
from strict_crossing_gate import exact,cross_exact
from mesh_report import mesh_report
p=Path(sys.argv[1]);out=Path(sys.argv[2]);m=PosedGLB(p);t0=time.monotonic()
srf={n: (n0,pr)for n0,_,n,pr in m.surfaces()}
def cat(n):
 if n.startswith(('new-hair.','hair.')):return 'hair'
 if n.startswith('new-head.')or n.split('/')[0]in ('head','eye.L','eye.R','mouth'):return 'head'
 return 'body'
fixedMaps={}
seamDivergences={}
def physical(x):
 n=x.name;n0,pr=srf[n];md=m.doc['meshes'][m.doc['nodes'][n0]['mesh']];mp=md.get('extras',{}).get('physicalVertexMap')
 if mp is None:
  if n not in fixedMaps:
   _,idx,ii=np.unique(x.points,axis=0,return_index=True,return_inverse=True);fixedMaps[n]=(idx,ii.reshape(-1))
  idx,ii=fixedMaps[n];Q=x.points[idx];delta=float(np.max(abs(Q[ii]-x.points)));seamDivergences[n]=max(seamDivergences.get(n,0),delta)
  # A coincident rest seam with nonmatching deformed positions remains
  # genuinely separate in native pose QA; no false weld.
  if delta>1e-7:return x
  return Part(n,Q,ii[x.triangles],x.two_sided)
 mp=np.array(mp,int);P=np.zeros((mp.max()+1,3));P[mp]=x.points;assert np.max(abs(P[mp]-x.points))<1e-8
 return Part(n,P,mp[x.triangles],x.two_sided)
def arr(ps):
 p,i,_=join(ps);return p,i
def perpair(A,B=None):
 cross=[]
 if B is None: pairs=itertools.combinations(A,2)
 else:pairs=itertools.product(A,B)
 for a,b in pairs:
  if np.any(a.points.max(0)<b.points.min(0))or np.any(b.points.max(0)<a.points.min(0)):continue
  c=cross_exact(a.points,a.triangles,b.points,b.triangles)
  if len(c):
   # exact pairs retained in receipt, witness by face midpoint in actual world
   z=(a.points[a.triangles[c[:,0]]].mean(1)+b.points[b.triangles[c[:,1]]].mean(1))/2
   cross.append(dict(A=a.name,B=b.name,count=len(c),pairs=c.tolist(),witnessRangeM=[z.min(0).tolist(),z.max(0).tolist()]))
 return cross
def topo(q):
 f=q.triangles;pt=q.points[f];area=np.linalg.norm(np.cross(pt[:,1]-pt[:,0],pt[:,2]-pt[:,0]),axis=1)
 E=defaultdict(list)
 for j,t in enumerate(f):
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
 p=len(q.points);tri=len(f);deg=int((area<1e-12).sum())
 return {'V':p,'T':tri,'boundary':sum(len(v)==1 for v in E.values()),'nonmanifold':sum(len(v)>2 for v in E.values()),'sameDirection':sum(len(v)==2 and v[0]==v[1]for v in E.values()),'degenerate':deg,'euler':p-len(E)+tri,'strictSelf':len(exact(q.points,f,np.ones(len(f),bool)))}
raw=m.parts();parts=[physical(x)for x in raw];by={k:[x for x in parts if cat(x.name)==k]for k in ['head','hair','body']}
topology={q.name:topo(q)for q in parts if cat(q.name)in ('hair','head')}
# Head+neck+body skin welded exact seam across separately authored parts.
if any(q.name.startswith('new-head.neck-')for q in parts):
 s=[q for q in parts if q.name.startswith(('new-head.craniofacial','new-head.neck-','skin.shared-body-field'))]
 pp,ff=arr(s);Q,ii=np.unique(np.round(pp,7),axis=0,return_inverse=True);ii=ii.reshape(-1);headSeam=topo(Part('head-neck-body-weld',Q,ii[ff]))
else:headSeam=None
cross={}
for a,b in [('head','hair'),('body','hair'),('head','body'),('head','head'),('hair','hair')]:
 r=perpair(by[a],by[b]if a!=b else None);cross[a+'×'+b]=r
 print(a,b,sum(q['count']for q in r),flush=True)
# Real native GLB pose samples, selected source state comparisons. 
states=[]
for clip in m.doc['animations']:
 name=clip['name']
 for t in [.25,.5,.75]:
  actual=m.parts(clip=name,time=t);p1,f1=arr(actual);p0,f0=arr(raw);assert np.array_equal(f0,f1);delta=np.linalg.norm(p1-p0,axis=1);q=[physical(x)for x in actual]
  tri=p1[f1];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
  z={'clip':name,'time':t,'maxDeltaMm':float(delta.max()*1000),'finite':bool(np.isfinite(p1).all()),'nearZeroDoubleArea':int((area<1e-12).sum()),'movedVertices':int((delta>1e-7).sum())}
  # Key native head, body and expression peak. Exact all pairs for actual
  # hair context in head-turn, selected physical face in expression.
  if t==.5:
   h=[x for x in q if cat(x.name)=='head'];g=[x for x in q if cat(x.name)=='hair'];b=[x for x in q if cat(x.name)=='body']
   z['headSelfByPart']={a.name:len(exact(a.points,a.triangles,np.ones(len(a.triangles),bool)))for a in h}
   z['headWithinPairs']=sum(x['count']for x in perpair(h))
   z['headHairPairs']=sum(x['count']for x in perpair(h,g))
   if name in ['Look right and return','Gentle wave and return','Step in place and return','Finger flex and return']:
    z['hairSelfByPart']={a.name:len(exact(a.points,a.triangles,np.ones(len(a.triangles),bool)))for a in g}
    z['hairWithinPairs']=sum(x['count']for x in perpair(g))
    z['bodyHairPairs']=sum(x['count']for x in perpair(b,g))
    z['headBodyPairs']=sum(x['count']for x in perpair(h,b))
  states.append(z);print(name,t,z.get('headWithinPairs'),z.get('headHairPairs'),flush=True)
res={'candidateSHA256':hashlib.sha256(p.read_bytes()).hexdigest(),'actualActiveTriangles':sum(len(q.triangles)for q in raw),'actualActiveParts':len(raw),'nativeSkinCount':len(m.doc['skins']),'nativeJointCount':len(m.doc['skins'][0]['joints']),'restPartTopology':topology,'combinedWeldedHeadNeckBodySkin':headSeam,'restCrossings':cross,'restCrossingsTotal':{k:sum(v['count']for v in x)for k,x in cross.items()},'nativeStates':states,'maxRestCoincidentNativePoseSeamDivergenceM':seamDivergences,'elapsedSeconds':time.monotonic()-t0,'scope':'actual native poses, strict noncoplanar triangle contacts incl inter-part. Visible intended overlaps and same-plane/coincident boundaries not counted as crossing; no continuous/swept guarantee.'}
out.write_text(json.dumps(res,indent=2)+'\n');print('QA DONE',res['elapsedSeconds'],res['restCrossingsTotal'],flush=True)
