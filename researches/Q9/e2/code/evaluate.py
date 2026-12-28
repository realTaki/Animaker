"""Frozen actual held source-vs-exact rejected corrective: material sections/volume, face folds, strict pair identities."""
import json,sys,time,importlib.util,collections,hashlib
from pathlib import Path
import numpy as np
import inspect_source as S,section as SEC
from build_corrective import support,read_unchecked,driver
R=Path(__file__).resolve().parent;C=R/'candidate'
def load(f):return json.loads(Path(f).read_text())
def camera(M):
 u=S.vec(M[86,:3,3]-M[85,:3,3]);l=S.vec(M[87,:3,3]-M[86,:3,3]);n=S.vec(np.cross(u,l))
 # outward-facing view across true native bend plane, then same view for both arms.
 if n[0]<0:n=-n
 return dict(target=M[86,:3,3].tolist(),direction=n.tolist(),orthographicHeight=.27,up=S.vec(u+l).tolist())
def geometric(P,F,sel):
 tri=P[F];G=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);d=np.linalg.norm(G,axis=1);N=G/np.maximum(d[:,None],1e-30);chosen=sel[F].any(1)
 E=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1);fi=np.tile(np.arange(len(F)),3);order=np.lexsort((E[:,1],E[:,0]));E=E[order];fi=fi[order]
 # canonical sorted edges exactly two triangle incidences, at least one in fixed region.
 starts=np.r_[0,np.flatnonzero(np.any(E[1:]!=E[:-1],axis=1))+1];ends=np.r_[starts[1:],len(E)];v=starts[(ends-starts)==2];pairs=np.c_[fi[v],fi[v+1]];pairs=pairs[chosen[pairs].any(1)]
 angles=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',N[pairs[:,0]],N[pairs[:,1]]),-1,1)))
 return dict(localFaces=int(chosen.sum()),localDegenerateIDs=np.flatnonzero(chosen&(d<=1e-12)),edgeCount=len(pairs),dihedralP95=float(np.quantile(angles,.95)),dihedralMax=float(angles.max()),minDoubleAreaMm2=float(d[chosen].min()*1e6))
def contacts(strict,meshes):
 # Entire actual source Torso/Coat pair universe, trim only by exact chosen local AABB aggregate.
 P=np.concatenate([v[0] for v in meshes]);F=np.concatenate([meshes[0][1],meshes[1][1]+len(meshes[0][0])]);sel=np.concatenate([v[2][v[1]].any(1) for v in meshes])
 tri=P[F];lo=tri.min(1);hi=tri.max(1);mn=lo[sel].min(0);mx=hi[sel].max(0);keep=((hi>=mn)&(lo<=mx)).all(1);assert np.all(keep[sel])
 ids=np.flatnonzero(keep);t0=time.monotonic();pairs=ids[strict.exact(P,F[ids],sel[ids])]
 n=len(meshes[0][1]);part={'skinSelf':set(),'coatSelf':set(),'skinCoat':set()}
 for a,b in pairs:
  v='skinSelf' if b<n else 'coatSelf' if a>=n else 'skinCoat';part[v].add((int(a),int(b)))
 return part,dict(chosenTriangles=int(sel.sum()),aabbKeptTriangles=len(ids),seconds=time.monotonic()-t0)
def weld_source(P,F):
 Q,idx,inv=np.unique(P,axis=0,return_index=True,return_inverse=True)
 return Q,inv[F],idx,inv
def eval_data(src,gate):
 fr=load(C/'freeze.json');assert all(S.sha(R/k)==v for k,v in fr['files'].items());p=load(R/'protocol.json')
 j,b=S.read(src);q,d=read_unchecked(C/'B-corrected.glb');assert S.sha(gate)==p['canonicalStrictGateSHA256']
 sg=importlib.util.spec_from_file_location('strict',gate);strict=importlib.util.module_from_spec(sg);sg.loader.exec_module(strict)
 rest=S.world(j);u=S.vec(rest[86,:3,3]-rest[85,:3,3]);l=S.vec(rest[87,:3,3]-rest[86,:3,3]);nrest=S.vec(u+l);E=rest[86,:3,3];meshes={}
 for ni in (190,192):
  A,F,pr,g,t,r=support(j,b,rest,ni);_,I,new=S.geom(q,d,ni);assert np.array_equal(F,I);D=S.acc(q,d,new['targets'][0]['POSITION']);DN=S.acc(q,d,new['targets'][0]['NORMAL']);sel=g>0;assert not np.any(D[~sel]) and not np.any(DN[~sel]);meshes[ni]=(A,F,D,sel)
 A,F,D,sel=meshes[190];P=A['POSITION'].astype(float);Pw,Fw,ix,inv=weld_source(P,F);tw=(Pw-E)@u;sw=sel[ix];refs=[SEC.section(Pw,Fw,tw,sw,t) for t in [0,.01,.02]];contract=SEC.clip_skin(Pw,Fw,tw,sw,0,.02);Q,I=SEC.clipped(Pw,contract);assert (len(Q),len(I))==(98,192)
 V0=SEC.volume(Q,I);areas=[SEC.area(SEC.points(Pw,a),nrest) for a in refs]
 # Only duplicate rows touched by this true local section/slab exhaustively compared, not all distant raw seam groups.
 matIDs=np.unique(np.r_[contract[0].ravel(),*[x[:,:2].astype(int).ravel() for x in refs]]);mdup=np.isin(inv,matIDs);resterr=float(np.linalg.norm(P[mdup]-Pw[inv[mdup]],axis=1).max());assert resterr==0
 result=dict(scope='Actual closed distal material slab and local physical geometry with identical source indices. Original raw skin/sleeve only; no full elbow volume truth, contact clearance outside tested domains or art guarantee.',freezeSHA256=S.sha(C/'freeze.json'),sourceSHA256=S.sha(src),rest=dict(slabV=len(Q),slabT=len(I),slabVolumeCm3=V0*1e6,projectedAreasMm2=[x*1e6 for x in areas],sectionCounts=[len(x) for x in refs],sectionDepthMetres=[0,.01,.02],exactSeamRestWeld=True,sourceNegativeUpperSlicesExcluded=True),rows=[])
 for row in [p['training'],*p['held']]:
  start=time.monotonic();a=next(x for x in j['animations'] if x['name']==row['clip']);ak=next(x for x in q['animations'] if x['name']==row['clip']);M=S.pose(j,b,a,row['time']);bt=S.bend(M);assert abs(bt-row['angleDeg'])<1e-7
  weights=[]
  for ni in (190,192):
   c=next(x for x in ak['channels'] if x['target']==dict(node=ni,path='weights'));sam=ak['samplers'][c['sampler']];ts=S.acc(q,d,sam['input']).ravel();val=S.acc(q,d,sam['output']).ravel();w=float(np.interp(row['time'],ts,val));weights.append(w)
  assert weights[0]==weights[1] and abs(weights[0]-driver(bt,S.bend(rest),p['training']['angleDeg']))<1e-6
  w=weights[0];uu=S.vec(M[86,:3,3]-M[85,:3,3]);ll=S.vec(M[87,:3,3]-M[86,:3,3]);nn=S.vec(uu+ll)
  armrows={};sets={};deg={}
  for arm,v in [('A',0.),('B',w)]:
   mes=[];rr={}
   for ni in (190,192):
    A,F,D,sel=meshes[ni];AA=dict(A);AA['POSITION']=A['POSITION'].astype(float)+v*D;PP,_=S.deform(j,b,M,ni,AA);ms=geometric(PP,F,sel);key=j['nodes'][ni]['name'];deg[arm,key]=set(ms.pop('localDegenerateIDs').tolist());ms['localDegenerate']=len(deg[arm,key]);rr[key]=ms;mes.append((PP,F,sel))
    if ni==190:
     WW=PP[ix];err=float(np.linalg.norm(PP[mdup]-WW[inv[mdup]],axis=1).max());assert err<2e-6,(row,arm,err)
     Q,I=SEC.clipped(WW,contract);volume=SEC.volume(Q,I)
     aa=[SEC.area(SEC.points(WW,a),nn) for a in refs]
     vv=volume/V0;ratios=np.asarray(aa)/np.asarray(areas)
     rr['material']=dict(volumeCm3=volume*1e6,volumeRatio=float(vv),volumeAbsLogError=float(abs(np.log(vv))),projectedAreasMm2=[x*1e6 for x in aa],areaRatios=ratios.tolist(),areaAbsLogError=float(np.mean(abs(np.log(ratios)))),materialDuplicatePoseMaxMm=err*1000)
   st,ct=contacts(strict,mes);sets[arm]=st;rr['contacts']={**ct,'counts':{k:len(x) for k,x in st.items()}}
   armrows[arm]=rr
  dd={k:dict(before=len(sets['A'][k]),after=len(sets['B'][k]),same=len(sets['A'][k]&sets['B'][k]),removed=len(sets['A'][k]-sets['B'][k]),new=len(sets['B'][k]-sets['A'][k])) for k in sets['A']}
  dg={k:len(deg['B',k]-deg['A',k]) for k in ('Torso','Coat')}
  rec=dict(**row,role='train' if row==p['training'] else 'held',actualBakedWeight=w,arms=armrows,strictPairChanges=dd,newDegenerate=dg,camera=camera(M),seconds=time.monotonic()-start)
  result['rows'].append(rec);(R/'evaluation'/'physical-result.json').write_text(json.dumps(result,indent=2));print(row['clip'],'weight',w,'volume',armrows['A']['material']['volumeRatio'],armrows['B']['material']['volumeRatio'],'new crossings',{k:v['new'] for k,v in dd.items()},'seconds',rec['seconds'],flush=True)
 held=[x for x in result['rows'] if x['role']=='held'];mm=lambda k,arm:np.mean([x['arms'][arm]['material'][k] for x in held])
 a,bvol=mm('volumeAbsLogError','A'),mm('volumeAbsLogError','B');aa,ab=mm('areaAbsLogError','A'),mm('areaAbsLogError','B')
 volnon=sum(x['arms']['B']['material']['volumeAbsLogError']<=x['arms']['A']['material']['volumeAbsLogError']+.02 for x in held)
 result['heldAggregate']=dict(volumeAbsLogErrorA=float(a),volumeAbsLogErrorB=float(bvol),volumeNonregressedWithTolerance=int(volnon),areaAbsLogErrorA=float(aa),areaAbsLogErrorB=float(ab))
 result['heldPhysicalGates']={'volumeGainAnd4of5':bool(bvol<=.8*a and volnon>=4),'areaGainNoRegress':bool(ab<=.9*aa and all(x['arms']['B']['material']['areaAbsLogError']<=x['arms']['A']['material']['areaAbsLogError']+.08 for x in held)),'noNewStrictOrDegenerate':all(all(v['new']==0 for v in x['strictPairChanges'].values()) and all(v==0 for v in x['newDegenerate'].values()) for x in held),'noLocalDihedralAdverseOver5deg':all(x['arms']['B'][k]['dihedralP95']<=x['arms']['A'][k]['dihedralP95']+5 for x in held for k in ('Torso','Coat'))}
 (R/'evaluation'/'physical-result.json').write_text(json.dumps(result,indent=2));print('FINAL',result['heldAggregate'],result['heldPhysicalGates'])
if __name__=='__main__':eval_data(Path(sys.argv[1]),Path(sys.argv[2]))
