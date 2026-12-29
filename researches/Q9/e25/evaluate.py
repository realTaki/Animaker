"""Independent actual native pose/surface/collision and same-camera evaluation, once per frozen candidate."""
from native import *
from tracks import V,G,setup,observations
from scipy.ndimage import binary_erosion,distance_transform_edt
from scipy.spatial import cKDTree
import math,time
from PIL import Image
from strict_crossing_gate import exact
sys.path.insert(0,'${ANIMAKE_PRIOR_SHOULDER_STUDY}');import render
t0=time.monotonic();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (D/'candidate-freeze.sha256').read_text().splitlines():
 h,p=line.split(maxsplit=1);assert sha(D/p.strip())==h
# Prior independent true nearest point-triangle routine; no fit correspondence/scoring reuse.
c=(O/'evaluate.py').read_text();env={'np':np,'math':math,'cKDTree':cKDTree};exec(c[c.index('def sample'):c.index('def main')],env);sample,nearest=env['sample'],env['nearest']
S,A,B=[load(D/f'{k}-native.glb')for k in ['source','A','B']];x=np.load(D/'candidate-private.npz');src=np.load(O/'PC-source-private.npz');tgt=np.load(O/'Mobile-source-private.npz')
assert np.array_equal(S['ids'][S['F']],src['F'])and np.array_equal(A['ids'][A['F']],tgt['F'])and np.array_equal(A['F'],B['F'])
assert np.array_equal(A['rawP'],B['rawP'])and np.array_equal(A['Jraw'],B['Jraw'])
a,b=A['g'],B['g'];assert a.doc==b.doc;same=[k for k in range(len(a.doc['accessors']))if np.array_equal(a.array(k),b.array(k))];assert len(same)==len(a.doc['accessors'])-1
act=np.searchsorted(A['ids'],x['active']);assert np.array_equal(A['ids'][act],x['active']);protect=~np.isin(A['ids'],x['active']);outside=np.flatnonzero(protect);assert np.array_equal(A['Wraw'][~np.isin(A['rawID'],x['active'])],B['Wraw'][~np.isin(A['rawID'],x['active'])])
assert np.array_equal(A['W'][protect],B['W'][protect])
tracks,_,rs,ra,ms,ma=setup(S,A,x['active']);rb=pose(B);center=V['center'];cfg=json.load(open(D/'clips.json'));span=cfg['camera']['spanM'];size=cfg['camera']['size'];views=cfg['camera']['views'];states=['rest',*cfg['held'],'H5_morph'];E=D/'evaluation';E.mkdir(exist_ok=False)
roi=V['reg'];aff=roi&np.isin(A['F'],act).any(1);sourceROI=V['sourceRegionFaceIDs'];assert len(A['F'])==3500 and len(S['F'])==16704
def topo(P,F):
 t=P[F];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);w=((t-np.roll(t,-1,axis=1))**2).sum((1,2));q=2*np.sqrt(3)*a/np.maximum(w,1e-30)
 return {'finite':bool(np.isfinite(P).all()),'degenerate':int((a<=1e-12).sum()),'minDoubleAreaM2':float(a.min()),'minTriangleQuality':float(q.min())}
def maskscore(x,y):
 e=x&~binary_erosion(x);f=y&~binary_erosion(y)
 return {'IoU':float((x&y).sum()/max((x|y).sum(),1)),'contourPx':float((distance_transform_edt(~e)[f].mean()+distance_transform_edt(~f)[e].mean())*.5)if e.any()and f.any()else None}
rows={}
for si,state in enumerate(states):
 clip=None if state=='rest' else ('H5' if state=='H5_morph' else state);morph={'All_M':.5}if state=='H5_morph'else None
 p={k:pose(z,clip,morph)for k,z in [('source',S),('A',A),('B',B)]};row={};pairs={};raw={}
 for k,z in [('source',S),('A',A),('B',B)]:
  f=z['F'];v=p[k];c=exact(v,f,np.ones(len(f),bool));pairs[k]=set(map(tuple,c.tolist()));row[k]={'actualTopology':topo(v,f),'actualFullStrictPairs':len(c)}
  np.savez_compressed(E/f'{state}-{k}-physical.npz',P=v,F=f,pairs=c)
  if k!='source':
   # Matched deterministic random actual target-surface samples, nearest original source local triangles.
   # Same sample seed and barycentric selection from actual target area; compare actual output not point-track residual.
   pts=sample(v,f[aff],600,np.random.default_rng(81220+si));d=nearest(pts,p['source'],S['F'][sourceROI])*1000;row[k]['actualTrueTargetToSourceLocalRMSmm']=float(np.sqrt(np.mean(d*d)));row[k]['actualTrueTargetToSourceLocalP95mm']=float(np.percentile(d,95))
   if clip and not morph:
    ob=observations(S,z,tracks,clip,rs,ra,ms,ma);tr={}
    for name,y in ob.items():tr[name]={'RMSmm':float(np.sqrt(np.mean(np.sum(y['residual']**2,axis=1)))),'n':len(y['residual'])}
    row[k]['actualHeldDisplacement']=tr;row[k]['equalGroupHeldDisplacementRMSmm']=float(np.sqrt(np.mean([r['RMSmm']**2 for r in tr.values()])))
  raw[k]={}
  for j,vw in enumerate(views):
   fowner=np.zeros(len(f),int)
   if k!='source':fowner[aff]=1
   mask,cl,wi,owner,dep,face=render.render(v-center,f,*vw,span,size,owner=fowner)
   raw[k][j]=(mask,owner,dep)
   for mode,im in [('clay',cl),('wire',wi),('mask',mask.astype('u1')*255),('affected-owner',(owner==1).astype('u1')*255)]:Image.fromarray(im).save(E/f'{state}-{k}-{j}-{mode}.png')
 row['B']['newExactMobilePairsVsA']=[list(z)for z in sorted(pairs['B']-pairs['A'])];row['B']['removedExactMobilePairsVsA']=[list(z)for z in sorted(pairs['A']-pairs['B'])]
 row['B']['actualProtectedPosedMaxM']=float(np.max(np.linalg.norm(p['B'][protect]-p['A'][protect],axis=1)))
 if state=='rest':row['B']['actualAllRestMaxM']=float(np.max(np.linalg.norm(p['B']-p['A'],axis=1)))
 for k in ['A','B']:
  m=[]
  for j in range(len(views)):
   st,_,sd=raw['source'][j];at,ao,ad=raw['A'][j];bt,bo,bd=raw['B'][j];vt,vo,vd=raw[k][j]
   # Exactly shared pixels for both arms, from true physical affected region; source full context visible.
   local=binary_erosion(st&at&bt,iterations=2)&((ao==1)|(bo==1));n=int(local.sum());q=maskscore(st,vt)
   q.update({'commonLocalPixels':n,'actualLocalCommonDepthRMSmm':float(np.sqrt(np.mean(((vd[local]-sd[local])*1000)**2)))if n>=100 else None})
   m.append(q)
  row[k]['views']=m
 rows[state]=row
 print(state,[(k,v['actualFullStrictPairs'],v.get('actualTrueTargetToSourceLocalRMSmm'),v.get('equalGroupHeldDisplacementRMSmm'))for k,v in row.items()], 'new',len(row['B']['newExactMobilePairsVsA']),flush=True)
held=[rows[x]for x in cfg['held']];motion=[rows[x] for x in states if x!='rest']
def agr(k):
 rr=[v[k] for v in held];vals=[v for r in rr for v in r['views']]
 depth=[x['actualLocalCommonDepthRMSmm']for x in vals];co=[x['contourPx']for x in vals]
 return {'heldDisplacementEqualGroupRMSmm':float(np.sqrt(np.mean([x['equalGroupHeldDisplacementRMSmm']**2 for x in rr]))),'heldSparseTrackRMSmm':float(np.sqrt(np.mean([r['actualHeldDisplacement']['vertices']['RMSmm']**2 for r in rr]))),'heldDenseTrackRMSmm':float(np.sqrt(np.mean([r['actualHeldDisplacement']['dense']['RMSmm']**2 for r in rr]))),'actualHeldMeanLocalSurfaceRMSmm':float(np.mean([x['actualTrueTargetToSourceLocalRMSmm']for x in rr])),'heldMeanLocalCommonDepthRMSmm':float(np.mean(depth))if all(x is not None for x in depth)else None,'heldActualMeanCropContourPx':float(np.mean(co))if all(x is not None for x in co)else None,'heldActualMeanCropIoU':float(np.mean([x['IoU']for x in vals])),'actualAllHeldMinimumCommonLocalPx':min(x['commonLocalPixels']for x in vals)}
a0,b0=agr('A'),agr('B');x0=a0['heldDisplacementEqualGroupRMSmm'];x1=b0['heldDisplacementEqualGroupRMSmm']
gates={'actualOnlyWeightAndNativeAttributesExact':True,'actualAllRestAndProtectedPosedExact':rows['rest']['B']['actualAllRestMaxM']<=1e-7 and all(r['B']['actualProtectedPosedMaxM']<=1e-7 for r in rows.values()),'actualAllFinitePositiveArea':all(r['B']['actualTopology']['finite']and not r['B']['actualTopology']['degenerate']for r in rows.values()),'actualSameTopologyNoNewStrictPairsOrCount':all(not r['B']['newExactMobilePairsVsA']and r['B']['actualFullStrictPairs']<=r['A']['actualFullStrictPairs']for r in rows.values()),'heldDisplacementRelative10Pct':x1<=.9*x0,'heldDisplacementAbsolutePoint2mm':x0-x1>=.2,'heldDenseSparseNoninferiorityPoint1mm':all(b0[k]<=a0[k]+.1 for k in ('heldSparseTrackRMSmm','heldDenseTrackRMSmm')),'allNativeMotionLocalSurfaceNoninferiorityPoint1mm':all(r['B']['actualTrueTargetToSourceLocalRMSmm']<=r['A']['actualTrueTargetToSourceLocalRMSmm']+.1 for r in motion),'heldCommonDepthNoninferiorityPoint1mm':a0['heldMeanLocalCommonDepthRMSmm'] is not None and b0['heldMeanLocalCommonDepthRMSmm'] is not None and b0['heldMeanLocalCommonDepthRMSmm']<=a0['heldMeanLocalCommonDepthRMSmm']+.1,'heldCropContourIoUNoninferior':a0['heldActualMeanCropContourPx']is not None and b0['heldActualMeanCropContourPx']is not None and b0['heldActualMeanCropContourPx']<=a0['heldActualMeanCropContourPx']+.3 and b0['heldActualMeanCropIoU']>=a0['heldActualMeanCropIoU']-.005}
out={'scope':'Independent readback of actual native held pose/morph, actual source/target correspondence in training disclosed. Pose diagnostics not captured motion. True source different native triangle topology; same-Mobile exact pair IDs, source full strict counts contextual not cross-topology IDs. Local common depth only where same actual source/A/B present and either A/B actual affected triangle visible; 2px erosion, >=100 qualified pixels. Whole fixed hip crop silhouettes. Actual sample nearest true native source semantic patch; no synthetic.','actualCandidateFreezeSHA256':sha(D/'candidate-freeze.sha256'),'actualPhysicalRoster':{'sourceT':len(S['F']),'targetT':len(A['F']),'targetPhysicalV':len(A['ids']),'actualAffectedFaces':int(aff.sum()),'actualQualifiedEditableRows':len(act),'allOtherAccessorArraysExact':len(same)},'states':rows,'aggregate':{'A':a0,'B':b0},'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values()),'actualEvalWallSeconds':time.monotonic()-t0}
(E/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('aggregate',out['aggregate'],'gates',gates,flush=True)
