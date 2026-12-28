"""Frozen actual source/arm bind and native poses, physical shape/feature/contacts/folds, no fitting."""
import json,sys,hashlib,time,collections
from pathlib import Path
import numpy as np
from prepare import import_module,sha,boundary
R=Path(__file__).resolve().parent
def load(p):return json.loads(Path(p).read_text())
def topo(P,F):
 E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);U,c=np.unique(np.sort(E,axis=1),return_counts=True,axis=0);L=boundary(F)
 G=P[F];area=np.linalg.norm(np.cross(G[:,1]-G[:,0],G[:,2]-G[:,0]),axis=1)
 return dict(V=len(P),T=len(F),E=len(U),Euler=len(P)-len(U)+len(F),boundaryCount=len(L),boundaryEdges=sum(map(len,L)),nonmanifold=int((c>2).sum()),degenerate=int((area<=1e-12).sum()),minDoubleAreaMm2=float(area.min()*1e6))
def lab_faces(P,F,sem,D):
 x=(P-D['origin'])@D['frame'];s=sem[F].mean(1);l=np.argmax(s,axis=1);l[x[F,0].mean(1)<-.025]=6;return l
def unit(v):return v/max(np.linalg.norm(v),1e-20)
def named_pair(a,b):
 names=('palm','pinky','ring','middle','index','thumb','cuff','TorsoContext','CoatContext')
 return names[min(a,b)]+'|'+names[max(a,b)]
def contact(strict,P,F,l,C,CF,CL):
 pairs=strict.exact(P,F,np.ones(len(F),bool));groups=collections.Counter(named_pair(l[a],l[b]) for a,b in pairs)
 U=np.r_[P,C];T=np.r_[F,CF+len(P)];chosen=np.r_[np.ones(len(F),bool),np.zeros(len(CF),bool)];b=strict.exact(U,T,chosen);x=b[(b[:,0]<len(F))&(b[:,1]>=len(F))]
 cross=collections.Counter(named_pair(l[a],CL[b-len(F)])for a,b in x)
 return dict(selfPairs=len(pairs),contextPairs=len(x),selfCategories=dict(groups),contextCategories=dict(cross))
def deform(K,P,J,W):
 A=np.sum(K[J]*W[...,None,None],axis=1);return np.einsum('nij,nj->ni',A[:,:3,:3],P)+A[:,:3,3]
def point_sections(P,F,sem,D):
 # 3 transverse widths per real digit, true source/native bind local bone frame.
 L=(P-D['origin'])@D['frame'];S=np.argmax(sem[F].mean(1),axis=1);out={}
 def cut(center,tan,chosen,w,u):
  z=(L-center)@tan;ids=F[chosen & (z[F].min(1)<0)&(z[F].max(1)>0)];pts=[]
  for f in ids:
   for a,b in zip(f,np.roll(f,-1)):
    if z[a]*z[b]<0:
     g=z[a]/(z[a]-z[b]);pts.append(L[a]+g*(L[b]-L[a]))
  if len(pts)<4:return None
  X=np.asarray(pts);return [float(np.ptp(X@w)*1000),float(np.ptp(X@u)*1000)]
 for f0,rod in enumerate(D['rods']):
  for k,c in [('proximal',(rod[0]+rod[1])*.5),('PIP',rod[1]),('DIP',rod[2])]:
   tang=unit(rod[1]-rod[0]) if k=='proximal' else unit(unit(rod[1]-rod[0])+unit(rod[2]-rod[1])) if k=='PIP' else unit(unit(rod[2]-rod[1])+unit(rod[3]-rod[2]))
   w=unit(np.array([0,0,1.])-tang*tang[2]);u=np.cross(tang,w);out[f'{f0+1}.{k}']=cut(c,tang,S==f0+1,w,u)
 # Palm only, excluding thumb branch at the x .025 station.
 out['palm']=cut(np.array([.025,0,0]),np.array([1.,0,0]),S==0,np.array([0,0,1.]),np.array([0,1.,0]))
 tips={}
 for f0,rod in enumerate(D['rods']):
  t=unit(rod[-1]-rod[-2]);z=(L-rod[-2])@t;sel=(sem[:,f0+1]>.45)&(z>0)
  if not sel.any():tips[str(f0+1)]=None
  else:
   ids=np.flatnonzero(sel);i=ids[np.argmax(z[ids])];tips[str(f0+1)]=L[i].tolist()
 return dict(widthThicknessMm=out,tipsLocal=tips)
def band_dihedral(P0,P,F,sem,D):
 E=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1);fi=np.tile(np.arange(len(F)),3);o=np.lexsort((E[:,1],E[:,0]));E=E[o];fi=fi[o];st=np.r_[0,np.flatnonzero(np.any(E[1:]!=E[:-1],1))+1];en=np.r_[st[1:],len(E)];s=st[(en-st)==2];pairs=np.c_[fi[s],fi[s+1]];ed=E[s]
 T=P[F];gn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);gn/=np.maximum(np.linalg.norm(gn,axis=1,keepdims=True),1e-30);ang=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',gn[pairs[:,0]],gn[pairs[:,1]]),-1,1)))
 m=(P0[ed].mean(1)-D['origin'])@D['frame'];s0=sem[ed].mean(1);out={}
 for f,rod in enumerate(D['rods']):
  for k in (1,2):
   t=unit(unit(rod[k]-rod[k-1])+unit(rod[k+1]-rod[k]));x=m-rod[k];z=x@t;rad=np.linalg.norm(x-z[:,None]*t,axis=1);sel=(abs(z)<=.006)&(rad<=.018)&(np.argmax(s0,1)==f+1)
   out[f'{f+1}.{k}']=dict(edges=int(sel.sum()),p95Deg=float(np.quantile(ang[sel],.95)) if sel.sum()>=3 else None)
 return out
def ctx_source(S,j,b,D):
 # fixed bind-local neighborhood of real native cuff; no hidden context selection per pose.
 allP=[];allJ=[];allW=[];allF=[];allL=[];node=[];off=0
 for ni in (190,192):
  A,F,p=S.geom(j,b,ni);L=(A['POSITION']-D['origin'])@D['frame'];sel=(L[:,0]>=-.085)&(L[:,0]<=-.035)&(np.linalg.norm(L[:,1:],axis=1)<.075);fsel=sel[F].any(1)
  if ni==190:fsel[D['faceIDs']]=False
  ff=F[fsel];ids=np.unique(ff);mp=np.full(len(L),-1,int);mp[ids]=np.arange(len(ids))+off;allP.append(A['POSITION'][ids]);allJ.append(A['JOINTS_0'][ids]);allW.append(A['WEIGHTS_0'][ids]);allF.append(mp[ff]);allL.append(np.full(len(ff),7 if ni==190 else 8));node.append((ni,len(ids)));off+=len(ids)
 return (np.concatenate(allP),np.concatenate(allJ),np.concatenate(allW),np.concatenate(allF),np.concatenate(allL),node)
def main():
 S=import_module('native_helper',Path(sys.argv[2]));strict=import_module('strict',Path(sys.argv[3]));src=Path(sys.argv[1]);plan=load(R/'prospective-plan.json');assert sha(sys.argv[3])==plan['actualInputs']['historicalStrictGateSHA256'];fr=load(R/'candidate'/'freeze.json');assert all(sha(R/k)==v for k,v in fr['files'].items())
 j,b=S.read(src);D=np.load(R/'source'/'hand-private.npz');P=D['P'];F=D['I'];rmap=D['rawToPhysical'];first=np.zeros(len(P),int)
 for i,v in enumerate(rmap):first[v]=i
 models={'source':(P,F,D['JOINTS_0'][first],D['WEIGHTS_0'][first],D['semantic'])}
 for a in 'AB':
  g=np.load(R/'candidate'/f'{a}-physical-private.npz');v=np.load(R/'candidate'/f'{a}-transfer-private.npz');models[a]=(g['P'],g['I'],v['physicalJoint'],v['physicalWeight'],v['semantic'])
 for q,(p,f,jj,ww,sem) in models.items():assert np.max(abs(ww.sum(1)-1))<1e-6
 ctx=ctx_source(S,j,b,D);C,CJ,CW,CF,CL,nodes=ctx
 array={};out=dict(freezeSHA256=sha(R/'candidate'/'freeze.json'),actualTopo={a:topo(p,f) for a,(p,f,jj,ww,sem) in models.items()},features={a:point_sections(p,f,s,D) for a,(p,f,jj,ww,s) in models.items()},contextTrianglesByMesh={str(k):int(np.count_nonzero(CL==m)) for k,m in ((190,7),(192,8))},rows=[])
 # Actual feature source-vs candidates: width/thickness absolute tolerance (2 mm or 10% source),
 # tip source distance ≤2mm (or 10% native digit length, stricter here width-sensitive).
 srcf=out['features']['source'];fe={}
 for a in ('A','B'):
  x=out['features'][a];ww={}
  for k,v in srcf['widthThicknessMm'].items():
   b0=x['widthThicknessMm'][k]
   if v is None or b0 is None:ww[k]=None
   else:ww[k]=dict(errorMm=np.abs(np.array(v)-b0).tolist(),passGate=bool(np.all(np.abs(np.array(v)-b0)<=np.maximum(2.,.1*np.asarray(v)))))
  tips={}
  for k,v in srcf['tipsLocal'].items():
   b0=x['tipsLocal'][k];length=float(np.linalg.norm(np.diff(D['rods'][int(k)-1],axis=0),axis=1).sum()*1000)
   tips[k]=None if v is None or b0 is None else dict(errorMm=float(np.linalg.norm(np.asarray(v)-b0)*1000),passGate=bool(np.linalg.norm(np.asarray(v)-b0)*1000<=max(2.,.1*length)))
  fe[a]=dict(width=ww,tips=tips)
 out['featureCompare']=fe
 for row in [dict(clip='bind',timeSeconds=0),*plan['actualHeldPoses']]:
  clip=row['clip'];ts=row['timeSeconds'];M=None if clip=='bind' else S.pose(j,b,next(a for a in j['animations'] if a['name']==clip),ts)
  if M is None:CC=C.copy();hOrigin=D['origin'];frame=D['frame']
  else:
   Q=[];off=0
   for ni,n in nodes:
    K=S.skinmat(j,b,M,ni);Q.append(deform(K,C[off:off+n],CJ[off:off+n],CW[off:off+n]));off+=n
   CC=np.concatenate(Q);m=M[87];hOrigin=m[:3,3];frame=np.c_[m[:3,1],-m[:3,0],m[:3,2]]
  array[f'{clip}_origin']=hOrigin;array[f'{clip}_frame']=frame
  rr=dict(**row,arms={})
  for a,(p,f,jj,ww,sem) in models.items():
   v=p.astype(float).copy() if M is None else deform(S.skinmat(j,b,M,190),p,jj,ww)
   array[f'{a}_{clip}_P']=v;array[f'{a}_I']=f
   rr['arms'][a]=dict(contact=contact(strict,v,f,lab_faces(p,f,sem,D),CC,CF,CL),topology=topo(v,f),dihedral=band_dihedral(p,v,f,sem,D))
  # Same-budget A/B counts comparable as counts, no same-pair ID claim. True source contact categories not automatically waived.
  s0,a0,b0=[rr['arms'][k]['contact'] for k in ('source','A','B')]
  extra={z:sorted(set(b0[z])-set(s0[z])-set(a0[z])) for z in ('selfCategories','contextCategories')}
  rr['newCategory'] =extra
  rr['contactPass']=all(b0[k]<=a0[k]+max(2,.1*a0[k]) for k in ('selfPairs','contextPairs')) and all(not v for v in extra.values()) and (clip!='bind' or b0['selfPairs']==0)
  out['rows'].append(rr);(R/'evaluation'/'physical.json').write_text(json.dumps(out,indent=2));print(clip,[(k,v['contact']['selfPairs'],v['contact']['contextPairs'])for k,v in rr['arms'].items()],rr['contactPass'],flush=True)
 held=out['rows'][1:];bvalues=[];avalues=[];adverse=[];missing=[]
 for r in held:
  for k,a in r['arms']['A']['dihedral'].items():
   b=r['arms']['B']['dihedral'][k]
   if a['p95Deg'] is None or b['p95Deg'] is None:missing.append([r['clip'],k]);continue
   avalues.append(a['p95Deg']);bvalues.append(b['p95Deg'])
   if b['p95Deg']>a['p95Deg']+5:adverse.append([r['clip'],k,b['p95Deg']-a['p95Deg']])
 out['foldAggregate']=dict(AmeanP95Deg=float(np.mean(avalues)),BmeanP95Deg=float(np.mean(bvalues)),adverse=adverse,missing=missing,roughnessGate=bool(np.mean(bvalues)<=.9*np.mean(avalues) and not adverse and not missing))
 out['contactGate']=all(x['contactPass'] for x in out['rows']);out['featureGate']=all(v is not None and v['passGate'] for x in out['featureCompare']['B'].values() for v in x.values())
 np.savez_compressed(R/'evaluation'/'posed-private.npz',**array);(R/'evaluation'/'physical.json').write_text(json.dumps(out,indent=2));print('FILLED',out['foldAggregate'],out['contactGate'],out['featureGate'],flush=True)
if __name__=='__main__':main()
