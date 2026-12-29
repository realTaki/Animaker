"""Locked matched two-arm brush assembly; inputs are observations and sanitized fixed context only."""
import os
from pathlib import Path
import json,sys,ast,time,hashlib,collections
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']);sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster
from strict_crossing_gate import exact,cross_exact,mesh
from tiny_glb import write,SIZE
from posed_glb import PosedGLB
SIZE[2]='VEC2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savej(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def imports(fn,need):
 tree=ast.parse(Path(fn).read_text());exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in need],type_ignores=[]),fn,'exec'),globals())
imports(os.environ['ANIMAKE_E18_FIT'],{'unit_octants','rings','volume','normal','topology','uvpack'})
LENS=np.array([[1,-1],[.6,.5],[0,1],[-.6,.5],[-1,-1],[-.6,-1],[0,-1],[.6,-1]],float)
imports(os.environ['ANIMAKE_E21_FIT'],{'section_ring'})
def camera(c):return Camera(c['target_m'],c['picture_height_m'],c['yaw_deg'],c['pitch_deg'],tuple(reversed(c['pixels'])))
def maskdata(m):
 edge=m&~binary_erosion(m);return edge,distance_transform_edt(~edge)
def contour(a,b,e0,d0):
 if not b.any():return float('inf')
 e,d=maskdata(b)
 if not e.any()or not e0.any():return float('inf')
 return float((d[e0].mean()+d0[e].mean())*.5)
def compose(N,L,n,lab):
 # Deterministic smallest semantic ID across separately rendered surfaces at exact depth ties.
 ahead=np.isfinite(n)&((n>N)|((n==N)&((L==0)|(lab<L))))
 N=np.where(ahead,n,N);L=np.where(ahead,lab,L);return N,L
def shape(Q,P0,I,coef):
 t0=np.arange(16)/15.;t=np.r_[np.repeat(t0,8),0,1];z=np.clip(1-t/.35,0,1);g=z*z*(3-2*z)
 w=np.where((t>=.2)&(t<=.9),np.sin(np.pi*(t-.2)/.7)**2,0)
 ctr=np.vstack([np.repeat(Q[:,:3],8,axis=0),Q[0,:3],Q[-1,:3]])
 P=P0.copy();P+=g[:,None]*coef[:3]/1000
 P[:,0]+=w*coef[3]/1000;P[:,2]+=w*coef[4]/1000
 P[:,[0,2]]+=coef[5]*g[:,None]*(P0[:,[0,2]]-ctr[:,[0,2]])
 P=P.astype('f4').astype(float)
 assert np.array_equal(P[np.r_[120:128,129]],P0[np.r_[120:128,129]].astype('f4').astype(float))
 return P
def root_t(P,I,s):
 rr,tt=s[0][1],s[-1][1];return (P[I].mean(1)[:,1]-rr)/(tt-rr)>.15
def valid_geom(P,I):
 q=topology(P,I);return q['strictSelf']==q['nonmanifold']==q['sameDirected']==q['degenerate']==q['boundary']==0 and q['Euler']==2 and q['signedVolumeM3']>0
def l2(c):return float(np.mean((c/np.array([2.5]*5+[.15]))**2))
def main():
 st=time.monotonic();obs=json.loads((D/'observations/controls.json').read_text())
 op=D/'observations/training-masks.npz';hp=D/'private-host/fixed-context.npz';assert sha(op)==obs['observedMaskSHA'] and sha(hp)==obs['privateHostSHA']
 A=np.load(op);K=np.load(hp);H,HI,HL,sourceID=[K[x]for x in ('P','I','labels','sourceTriangleIDs')]
 labels=obs['sourceLabels'];names=obs['selectedNames'];ids=np.asarray(obs['selectedIDs'],int);n=len(names);assert n==14
 target=A['isolated'];trueIDs=A['visibleIDs'];over=A['overlap'];C=[camera(x) for x in obs['globalCameras']]
 cs=[[camera(c)for c in a['cameras']]for a in obs['lockObservations']]
 targets={i:[maskdata(m)for m in target[i]]for i in range(n)}
 root=[obs['sourceAssistedRootAnchors'][name] for name in names];anch=np.array([r['qualified']for r in root]);F=np.array([r['fixedPoint'] if a else [0,0,0]for r,a in zip(root,anch)])
 station=[np.array(a['stations'])for a in obs['lockObservations']];Q=[];base=[];I=[]
 for i,s in enumerate(station):
  S=s.copy();S[:,3:]=np.maximum(S[:,3:],.00025);t=(S[:,1]-S[0,1])/(S[-1,1]-S[0,1]);assert np.all(np.diff(t)>0)
  q=np.column_stack([np.interp(np.linspace(0,1,16),t,S[:,j])for j in range(5)])
  axis=0 if np.median(S[:,3])>=np.median(S[:,4])else 2;minor=2 if axis==0 else 0;sign=1 if np.median(S[:,minor])>=0 else -1
  p,f=section_ring(q,'lens'if i<7 else'ellipse',axis,sign)
  Q.append(q);base.append(p);I.append(f)
 Q=np.asarray(Q);base=np.asarray(base);I=np.asarray(I);initial=base.astype('f4').astype(float)
 assert initial.shape==(14,130,3)and I.shape==(14,256,3)
 for p,f in zip(initial,I):assert valid_geom(p,f)
 # Exact known fixed scene raster and triangle AABB preflight; no selected source geometry in this process.
 FD=[];FL=[]
 for c in C:
  hit,_,near=raster(c(H),HI,c.size,one_sided=False);lab=np.zeros(c.size,np.int16);lab[hit>=0]=HL[hit[hit>=0]]
  FD.append(near);FL.append(lab)
 FD=np.asarray(FD);FL=np.asarray(FL);Hlo=H[HI].min(1);Hhi=H[HI].max(1)
 def local_score(i,p):
  result=[]
  for j,c in enumerate(cs[i]):
   hit,_,_=raster(c(p),I[i],c.size,one_sided=False);e,d=targets[i][j];result.append(contour(target[i,j],hit>=0,e,d))
  return np.asarray(result)
 def global_near(i,p):
  return np.array([raster(c(p),I[i],c.size,one_sided=False)[2]for c in C])
 def others_depth(DP,i=-1):
  N=FD.copy();L=FL.copy()
  for j,d in enumerate(DP):
   if j==i:continue
   N,L=compose(N,L,d,ids[j])
  return N,L
 def order_score(L):return np.array([np.mean((L[j]!=trueIDs[j])[over[j]])for j in range(3)])
 def roots(p):
  cap=p[:,-2];dist=np.linalg.norm(cap-F,axis=1)*1000;dist[~anch]=0
  q=cap[:7];pair=np.linalg.norm(q[:,None]-q[None,:],axis=-1)*1000;offd=pair[np.triu_indices(7,1)]
  return dist,float(offd.max()),float(dist[anch].mean()+offd.mean())
 # Pair record keys name i,j; retain actual same-topology pair identity for A/B; host triangles by original native ID.
 def hostpair(i,p):
  keep=np.flatnonzero((Hhi>=p.min(0)).all(1)&(Hlo<=p.max(0)).all(1))
  if not len(keep):return []
  pairs=cross_exact(p,I[i],H,HI[keep]);other=keep[pairs[:,1]]
  of=root_t(p,I[i],station[i])
  return [(names[i],labels[HL[j]-1],int(a),int(sourceID[j]),bool(of[a]))for (a,_),j in zip(pairs,other)]
 def lockpair(i,j,p,q):
  if i>j:return lockpair(j,i,q,p)
  if (p.min(0)>q.max(0)).any()or(q.min(0)>p.max(0)).any():return []
  k=cross_exact(p,I[i],q,I[j]);u=root_t(p,I[i],station[i]);v=root_t(q,I[j],station[j])
  return [(names[i],names[j],int(a),int(b),bool(u[a]and v[b]))for a,b in k]
 def all_contacts(P):
  d={(i,-1):hostpair(i,p)for i,p in enumerate(P)}
  for i in range(n):
   for j in range(i+1,n):d[i,j]=lockpair(i,j,P[i],P[j])
  return d
 def changed_contacts(P,i,p):
  d={(i,-1):hostpair(i,p)}
  for j in range(n):
   if j!=i:d[min(i,j),max(i,j)]=lockpair(i,j,p,P[j])
  return d
 def totals(d):
  a=collections.Counter();b=collections.Counter()
  for rows in d.values():
   for i,j,k,l,off in rows:
    key='|'.join(sorted((i,j)));a[key]+=1;b[key]+=int(off)
  return int(sum(b.values())),int(sum(a.values())),a,b
 def contactjson(d):
  off,total,a,b=totals(d);return {'offroot':off,'total':total,'categories':dict(a),'offrootCategories':dict(b),'actualPairIdentities':[list(row)for v in d.values()for row in v]}
 initLocal=np.asarray([local_score(i,p)for i,p in enumerate(initial)])
 initGlobal=np.asarray([global_near(i,p)for i,p in enumerate(initial)])
 initOrder=order_score(others_depth(initGlobal)[1]);initRoot,initSpread,initRootCost=roots(initial)
 initContact=all_contacts(initial);ioff,itot,icat,_=totals(initContact)
 print('initial contacts offroot/total',ioff,itot,'order',initOrder.tolist(),'root spread',initSpread,'setup sec',time.monotonic()-st,flush=True)
 pre={'setupSeconds':time.monotonic()-st,'initialIsolatedContourPx':initLocal.tolist(),'initialOverlapMismatchFraction':initOrder.tolist(),'initialRootToAnchorsMm':initRoot.tolist(),'initialFrontRootMaxSpreadMm':initSpread,'initialContact':contactjson(initContact)}
 savej(D/'initial-receipt.json',pre)
 O=D/'private-candidates';O.mkdir(mode=0o700)
 np.savez(O/'initial.npz',P=initial,I=I,Q=Q,controls=np.zeros((n,6)))
 def run(arm):
  start=time.monotonic();P=initial.copy();coef=np.zeros((n,6));E=initLocal.copy();DP=initGlobal.copy();CC=dict(initContact);order=initOrder.copy();r,spread,rc=roots(P);off,total,cat,_=totals(CC)
  records=[];steps=[]
  for pas,step in enumerate((1.,.5)):
   for i in range(n):
    if time.monotonic()-start>600:raise TimeoutError(arm+' 10m cap: no official comparison')
    if arm=='B':Nother,Lother=others_depth(DP,i)
    for k in range(6):
     current=(float(E[i].mean()),l2(coef[i])) if arm=='A' else (off,total,float(order.mean()),rc,float(E[i].mean()),l2(coef[i]))
     best=(current,None);attempt=[]
     for direction in (-1,1):
      if time.monotonic()-start>600:raise TimeoutError(arm+' 10m cap: no official comparison')
      c0=coef[i].copy();m=2.5 if k<5 else .15;c0[k]=np.clip(c0[k]+direction*step*m,-m,m)
      trial={'pass':pas,'lock':names[i],'control':k,'direction':direction,'parameters':c0.tolist(),'clippedDuplicate':bool(np.array_equal(coef[i],c0))}
      if trial['clippedDuplicate']:trial['reason']='duplicate slot';records.append(trial);continue
      p=shape(Q[i],base[i],I[i],c0)
      if not valid_geom(p,I[i]):trial['reason']='self/topology';records.append(trial);continue
      e=local_score(i,p);trial['isolatedContourPx']=[float(x)if np.isfinite(x)else None for x in e]
      if not np.isfinite(e).all()or np.any(e>initLocal[i]+.5+1e-12):trial['reason']='isolated contour guard';records.append(trial);continue
      if arm=='A':
       score=(float(e.mean()),l2(c0));full=(p,c0,e,None,None,None,None,None,None,None)
      else:
       test=P.copy();test[i]=p;nr,ns,nrc=roots(test);trial['rootToAnchorMm']=float(nr[i])if anch[i]else None;trial['frontRootSpreadMm']=ns
       if (nr[anch]>initRoot[anch]+.5+1e-12).any()or ns>initSpread+.5+1e-12:trial['reason']='root guard';records.append(trial);continue
       dd=global_near(i,p);_,ll=compose(Nother,Lother,dd,ids[i]);no=order_score(ll);trial['overlapMismatch']=no.tolist()
       if (no>initOrder+.02+1e-12).any():trial['reason']='ordering guard';records.append(trial);continue
       new=changed_contacts(P,i,p);TC=dict(CC);TC.update(new);nf,nt,ncat,noc=totals(TC);trial['offroot']=nf;trial['total']=nt;trial['newCategories']=sorted(set(ncat)-set(icat))
       if trial['newCategories']:trial['reason']='new contact category';records.append(trial);continue
       score=(nf,nt,float(no.mean()),nrc,float(e.mean()),l2(c0));full=(p,c0,e,dd,TC,no,nr,ns,nrc,(nf,nt,ncat))
      trial['score']=list(score);trial['reason']='eligible';trial['accepted']=False;records.append(trial)
      if score<best[0]:best=(score,(full,len(records)-1))
     if best[1] is not None:
      (p,c0,e,dd,TC,no,nr,ns,nrc,cc),ix=best[1];P[i]=p;coef[i]=c0;E[i]=e;records[ix]['accepted']=True
      if arm=='B':DP[i]=dd;CC=TC;order=no;r,spread,rc=nr,ns,nrc;off,total,cat=cc
   steps.append({'pass':pas,'elapsedSeconds':time.monotonic()-start,'accepted':sum(x.get('accepted',False)for x in records),'contourMeanPx':float(E.mean())})
   print(arm,'pass',pas,'elapsed',steps[-1],'joint cached',off,total,flush=True)
  assert len(records)==336
  elapsed=time.monotonic()-start
  # A's post-fit assembly diagnostics are not inputs to any A proposal. B uses the same starting seed, not A.
  if arm=='A':CC=all_contacts(P);DP=np.array([global_near(i,p)for i,p in enumerate(P)]);order=order_score(others_depth(DP)[1]);r,spread,rc=roots(P)
  else:
   actual=all_contacts(P);assert contactjson(CC)==contactjson(actual)
   assert np.array_equal(order,order_score(others_depth(DP)[1]))
  jf=contactjson(CC)
  np.savez(O/f'{arm}.npz',P=P,I=I,Q=Q,controls=coef)
  savej(D/f'{arm}-proposals.json',records)
  rr={'proposalSlots':len(records),'actualNonduplicate':sum(not a['clippedDuplicate']for a in records),'acceptedCount':sum(a.get('accepted',False)for a in records),'reasons':dict(collections.Counter(a['reason']for a in records)),'fitSeconds':elapsed,'passes':steps,'isolatedContourPx':E.tolist(),'rootToAnchorsMm':r.tolist(),'frontRootMaxSpreadMm':spread,'rootPenalty':rc,'overlapMismatchFraction':order.tolist(),'contact':jf,'controls':coef.tolist(),'exactTipI':bool(np.array_equal(P[:,np.r_[120:128,129]],initial[:,np.r_[120:128,129]])),'geometry':{name:topology(p,f)for name,p,f in zip(names,P,I)},'physicalCandidateSHA':sha(O/f'{arm}.npz')}
  print('final',arm,'fit sec',elapsed,'accepted',rr['acceptedCount'],'contacts',jf['offroot'],jf['total'],'order',order.tolist(),'spread',spread,flush=True)
  return P,rr
 results={}
 for arm in ('A','B'):
  P,rr=run(arm);results[arm]=rr
  savej(D/f'{arm}-fit-receipt.json',rr)
 # Complete scene private native geometric diagnostic GLBs with independently editable names and exact UV/position readback.
 exportStart=time.monotonic()
 for arm in ('A','B'):
  P=np.load(O/f'{arm}.npz')['P'];nodes=[];meshes=[];exports={}
  for i,name in enumerate(names):
   p,f,norm,uv,mi,uvrec=uvpack(P[i],I[i]);nodes.append({'name':name,'mesh':len(meshes)});meshes.append({'name':name,'primitives':[{'attributes':{'POSITION':p,'NORMAL':norm,'TEXCOORD_0':uv},'indices':f.ravel(),'material':0}]})
   exports[name]={'physicalTriangles':len(I[i]),'attributeChart':uvrec,'index':len(meshes)-1,'mappedPhysicalExact':bool(np.array_equal(p[f],P[i][I[i]]))}
  for lab in sorted(np.unique(HL)):
   f=HI[HL==lab];u=np.unique(f);p=H[u].astype('f4').astype(float);f=np.searchsorted(u,f);name='fixed-'+labels[lab-1]
   nodes.append({'name':name,'mesh':len(meshes)});meshes.append({'name':name,'primitives':[{'attributes':{'POSITION':p,'NORMAL':normal(p,f)},'indices':f.ravel(),'material':1}]})
  fn=O/f'{arm}-assembly.glb';write(fn,nodes,meshes,materials=[{'name':'separate brush','doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[.8,.77,.72,1]}},{'name':'fixed source context','doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[.67,.66,.64,1]}}])
  glb=PosedGLB(fn)
  for i,name in enumerate(names):
   p,f,norm,uv,mi,uvrec=uvpack(P[i],I[i]);_,v,ix,_=mesh(fn,name,0);assert np.array_equal(v,p)and np.array_equal(ix,f)and np.array_equal(v[ix],P[i][I[i]])
   prim=glb.doc['meshes'][i]['primitives'][0] if hasattr(glb,'doc') else None
   if prim is None: prim=glb.json['meshes'][i]['primitives'][0]
   assert np.array_equal(glb.array(prim['attributes']['TEXCOORD_0']),uv.astype('f4'))
  for lab in sorted(np.unique(HL)):
   f=HI[HL==lab];u=np.unique(f);_,v,ix,_=mesh(fn,'fixed-'+labels[lab-1],0);assert np.array_equal(v,H[u].astype('f4').astype(float))and np.array_equal(ix,np.searchsorted(u,f))
  results[arm]['export']={'standardGLBSHA':sha(fn),'nativeSelectedPhysicalT':int(I.size//3),'nativeFixedHairT':int((HL<=26).sum()),'actualNativeNodeCount':len(nodes),'standardSelectedP_I_UVReadback':True,'fixedContextP_IReadbackExactFloat32':True,'parts':exports}
 result={'observationsSHA':sha(op),'controlReceiptSHA':sha(D/'observations/controls.json'),'fixedContextSHA':sha(hp),'initialSHA':sha(O/'initial.npz'),'initialReceiptSHA':sha(D/'initial-receipt.json'),'arms':results,'exportSeconds':time.monotonic()-exportStart,'totalFitStageSeconds':time.monotonic()-st,'depthTiePolicy':'smallest semantic label at exact composite depth ties'}
 savej(D/'fit-receipt.json',result)
 savej(D/'candidate-freeze.json',{'protocolSHA':sha(D/'protocol.md'),'prefitSHA':sha(D/'prefit.sha256'),'fitReceiptSHA':sha(D/'fit-receipt.json'),'candidateFiles':{p.name:sha(p)for p in sorted(O.iterdir())},'proposalLogSHA':{k:sha(D/f'{k}-proposals.json')for k in ('A','B')},'beforeHeldTrueGeometry':True})
if __name__=='__main__':main()
