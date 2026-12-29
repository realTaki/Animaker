"""One bounded local native-host contact correction; only old B, observed masks and known nonselected host."""
import os
from pathlib import Path
import sys,ast,json,time,hashlib,collections,itertools
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).parent;W=Path(os.environ['ANIMAKE_E21_WORK']).resolve(strict=True);R=Path(os.environ['ANIMAKE_REPO']).resolve(strict=True);sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster
from strict_crossing_gate import exact,cross_exact,mesh
from tiny_glb import write,SIZE
from posed_glb import PosedGLB
SIZE[2]='VEC2'
s=ast.parse((Path(os.environ['ANIMAKE_E18_WORK']).resolve(strict=True)/'fit.py').read_text());need={'sha','volume','normal','topology','uvpack'}
exec(compile(ast.Module(body=[x for x in s.body if isinstance(x,ast.FunctionDef)and x.name in need],type_ignores=[]),'same_e21_helpers','exec'))
def metric(a,b,cutoff):
 A=a&~binary_erosion(a);B=b&~binary_erosion(b);da=distance_transform_edt(~A);db=distance_transform_edt(~B);y=np.arange(a.shape[0])[:,None]<=cutoff;Ar=A&y;Br=B&y
 if not A.any()or not B.any()or not Ar.any()or not Br.any():raise RuntimeError('unobserved native boundary ROI')
 return {'iou':float((a&b).sum()/max((a|b).sum(),1)),'wholeBoundaryPx':float((da[B].mean()+db[A].mean())*.5),'rootBoundaryPx':float((da[Br].mean()+db[Ar].mean())*.5),'rootBoundaryCounts':[int(Ar.sum()),int(Br.sum())]}
def deform(P,centers,width,alpha,beta):
 p=P.copy();Q=p[:128].reshape(16,8,3);old=P[:128].reshape(16,8,3);t=np.arange(16)/15;g=np.clip((1/3-t)/(1/3-.20),0,1);g=g*g*(3-2*g);g[t>=1/3]=0
 for j in [0,1,7]:
  x=old[:,j,0]-centers[:,0];Q[:,j,0]-=np.minimum(.004,alpha*g*np.maximum(x,0))
  if j in (0,7):
   z=centers[:,2]-old[:,j,2];Q[:,j,2]+=np.minimum(.004,beta*g*np.maximum(x/width,0)*np.maximum(z,0))
 p=p.astype('f4').astype(float)
 assert np.array_equal(p[40:128],P[40:128])and np.array_equal(p[-2:],P[-2:])and np.array_equal(p[:,1],P[:,1])
 assert np.array_equal(p[:128].reshape(16,8,3)[:,2:7],old[:,2:7]) # central ridge j2/j6 and negative half
 return p
def cstats(P,I,H,HI,labels,ids,y0,y1):
 pairs=cross_exact(P.astype(float),I,H.astype(float),HI);cat=labels[pairs[:,1]];frac=(P[I[pairs[:,0]]].mean(1)[:,1]-y0)/(y1-y0);off=frac>.15
 return {'strictPairs':len(pairs),'offRootStrictPairs':int(off.sum()),'categories':dict(collections.Counter(map(str,cat))),'offRootCategories':dict(collections.Counter(map(str,cat[off])))},np.c_[pairs[:,0],ids[pairs[:,1]]]
def physical(g):return bool(g['Euler']==2 and g['T']==256 and g['V']==130 and g['boundary']==g['nonmanifold']==g['sameDirected']==g['degenerate']==g['strictSelf']==0 and g['signedVolumeM3']>0)
if __name__=='__main__':
 st=time.monotonic();obs=json.loads((D/'observations/observed-case.json').read_text());q=obs['observedControls'];prior=W/'private-candidates/front-edge-1-B.npz';assert sha(prior)==obs['priorBPhysicalSHA'];a=np.load(prior);P,I=a['P'],a['I']
 y0=q['stations'][0][1];y1=q['stations'][-1][1];S=np.asarray(q['stations'],float);S[:,3:]=np.maximum(S[:,3:],.00025);t=(S[:,1]-S[0,1])/(S[-1,1]-S[0,1]);tt=np.linspace(0,1,16);centers=np.column_stack([np.interp(tt,t,S[:,j])for j in range(3)]);width=np.interp(tt,t,S[:,3]);assert np.array_equal(P[-2:],centers[[0,-1]].astype('f4').astype(float))
 H0=D/'private-host/known-nonselected-context.npz';assert sha(H0)==obs['sanitizedHostSHA'];z=np.load(H0);H,HI,L=z['P'],z['I'],z['labels'];Q=H[HI];ids=np.flatnonzero(((Q.max(1)>=P.min(0)-.0041)&(Q.min(1)<=P.max(0)+.0041)).all(1));u=np.unique(HI[ids]);H=H[u];HI=np.searchsorted(u,HI[ids]);labels=L[ids]
 train=[0,90,45,-45];sources=[];cams=[];c=q['cameras'][0];cutoff=float(q['rowPairs'][0]['row']+(q['rowPairs'][-1]['row']-q['rowPairs'][0]['row'])/3)
 for yaw in train:
  mpath=W/'observations'/f'front-edge-1-y{yaw}-mask.png' if yaw in (0,90)else D/'observations'/f'y{yaw:+03d}-source-mask.png'
  expect=q['sourceRasterHashes'][mpath.name]if yaw in (0,90)else next(x['sourceMaskSHA'] for x in obs['newOblique']if x['yaw']==yaw);assert sha(mpath)==expect
  sources.append(np.asarray(Image.open(mpath))>0);cams.append(Camera(c['target_m'],c['picture_height_m'],yaw,0,(512,512)))
 def rows(p):
  out=[]
  for c,s in zip(cams,sources):
   h,_,_=raster(c(p),I,c.size,one_sided=False);out.append({'yaw':c.yaw,**metric(s,h>=0,cutoff)})
  return out
 baseline,basepairs=cstats(P,I,H,HI,labels,ids,y0,y1);baseView=rows(P);baseG=topology(P,I);assert baseline['categories']['front-edge-6']==36 and baseline['offRootCategories']['front-edge-6']==11
 actual=[];target='front-edge-6';bs=set(map(tuple,basepairs));M0=baseline['categories'];M1=baseline['offRootCategories'];by={}
 for alpha,beta in itertools.product([0,.16,.32,.48,.64],repeat=2):
  t0=time.monotonic();p=deform(P,centers,width,alpha,beta);delta=np.linalg.norm(p-P,axis=1);g=topology(p,I);metrics=rows(p)
  contacts,pairs=cstats(p,I,H,HI,labels,ids,y0,y1);cs=contacts['categories'];off=contacts['offRootCategories']
  catok=all(cs.get(k,0)<=M0.get(k,0)for k in set(cs)|set(M0)if k!=target)and all(off.get(k,0)<=M1.get(k,0)for k in set(off)|set(M1)if k!=target)
  maskok=all(a['wholeBoundaryPx']<=b['wholeBoundaryPx']+.5 for a,b in zip(metrics,baseView))and all(a['rootBoundaryPx']<=b['rootBoundaryPx']+.5 for a,b in zip(metrics[2:],baseView[2:]))
  rec={'alpha':alpha,'beta':beta,'geometry':g,'views':metrics,'contact':contacts,'targetTotal':cs.get(target,0),'targetOffRoot':off.get(target,0),'newExactContactPairsVsB':len(set(map(tuple,pairs))-bs),'maxDisplacementMm':float(delta.max()*1000),'changedPositions':int(np.count_nonzero(delta)),'actualOtherContextNonincrease':bool(catok),'trainingContourGate':bool(maskok),'qualifies':bool(physical(g)and catok and maskok),'seconds':time.monotonic()-t0}
  rec['rank']=[rec['targetOffRoot'],rec['targetTotal'],float(np.mean([x['rootBoundaryPx']for x in metrics[2:]])),rec['maxDisplacementMm'],alpha,beta]
  actual.append(rec)
  if rec['qualifies']:by[(alpha,beta)]=rec
  print(alpha,beta,'target',rec['targetTotal'],rec['targetOffRoot'],'other',catok,'contour',maskok,'d',rec['maxDisplacementMm'],flush=True)
 assert (0,0) in by and np.array_equal(deform(P,centers,width,0,0),P)
 selected=min(by.values(),key=lambda x:x['rank'])
 improves=tuple(selected['rank'][:2])<tuple(by[(0,0)]['rank'][:2])
 out={'totalSearchProposals':len(actual),'qualifiedProposals':len(by),'baselineContact':baseline,'baselineViews':baseView,'rootCutoffRowPx':cutoff,'actualHostTrianglesAABBExpanded':len(HI),'sourceContextCollisionOnly':True,'actualProposals':actual,'selected':selected if improves else None,'abstained':not improves,'elapsedSearchSeconds':time.monotonic()-st}
 (D/'fit-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
 if not improves:
  (D/'candidate-freeze.json').write_text(json.dumps({'prefitSHA':sha(D/'prefit.sha256'),'fitReceiptSHA':sha(D/'fit-receipt.json'),'abstained':True},indent=2)+'\n');print('ABSTAIN',flush=True);raise SystemExit(0)
 p=deform(P,centers,width,selected['alpha'],selected['beta']);v,i,n,uv,mi,ur=uvpack(p,I)
 oldGLB=W/'private-candidates/front-edge-1-B.glb';assert sha(oldGLB)==obs['priorBGLBSHA'];g0=PosedGLB(oldGLB);pr0=next(z[3]for z in g0.surfaces());u0=g0.array(pr0['attributes']['TEXCOORD_0']);_,v0,i0,_=mesh(oldGLB,'front-edge-1',0);assert np.array_equal(v0,P[mi])and np.array_equal(i0,i)and np.array_equal(u0,uv.astype('f4'))
 O=D/'private-candidate';O.mkdir(mode=0o700,exist_ok=True);fn=O/'front-edge-1-local.glb'
 write(fn,[{'name':'front-edge-1','mesh':0}],[{'name':'front-edge-1','primitives':[{'attributes':{'POSITION':v,'NORMAL':n,'TEXCOORD_0':uv},'indices':i.ravel(),'material':0}]}],materials=[{'name':'geometry diagnostic','doubleSided':False,'pbrMetallicRoughness':{'baseColorFactor':[.8,.77,.72,1],'roughnessFactor':.8}}])
 _,v1,i1,_=mesh(fn,'front-edge-1',0);g1=PosedGLB(fn);u1=g1.array(next(z[3]for z in g1.surfaces())['attributes']['TEXCOORD_0']);assert np.array_equal(v1,v)and np.array_equal(i1,i0)and np.array_equal(u1,u0)and np.array_equal(v1[i1],p[I])
 np.savez(O/'front-edge-1-local.npz',P=p,I=I)
 receipt={'prefitSHA':sha(D/'prefit.sha256'),'fitReceiptSHA':sha(D/'fit-receipt.json'),'abstained':False,'priorBPhysicalSHA':sha(prior),'priorBGLBSHA':sha(oldGLB),'candidatePhysicalSHA':sha(O/'front-edge-1-local.npz'),'standardGLBSHA':sha(fn),'exactIndexAndUVRelativeToB':True,'exactProtectedP':bool(np.array_equal(p[40:],P[40:])),'changedPhysicalVertices':selected['changedPositions'],'parameters':[selected['alpha'],selected['beta']]}
 (D/'candidate-freeze.json').write_text(json.dumps(receipt,indent=2)+'\n');print('SELECT',receipt,selected['targetTotal'],selected['targetOffRoot'],flush=True)
