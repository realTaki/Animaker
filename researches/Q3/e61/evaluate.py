"""Post-freeze independent actual native held mask, surface and contact evaluation."""
from common import *
from scipy.ndimage import binary_erosion,distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image,ImageDraw,ImageFont
def topology(S,P,F):
 raw=F[:,[[0,1],[1,2],[2,0]]].reshape(-1,2);E,ix,iv,ct=np.unique(np.sort(raw,axis=1),axis=0,return_index=True,return_inverse=True,return_counts=True)
 sd=sum(int(np.array_equal(raw[iv==k][0],raw[iv==k][1]))for k in np.flatnonzero(ct==2))
 area=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)/2
 adj=coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(P),len(P))).tocsr()
 comp=connected_components(adj,directed=False)[0];bd=E[ct==1];deg=np.bincount(bd.ravel(),minlength=len(P));cyc=bool(len(bd)==7 and len(np.flatnonzero(deg))==7 and np.all(deg[deg>0]==2))
 own=S.exact(P,F,np.ones(len(F),bool))
 return {'V':len(P),'T':len(F),'components':int(comp),'Euler':len(P)-len(E)+len(F),'boundaryEdges':len(bd),'validSingleSevenEdgeBoundary':cyc,'sameDirected':sd,'nonmanifold':int((ct>2).sum()),'degenerate':int((area<=1e-12).sum()),'minAreaMM2':float(area.min()*1e6),'isolatedStrictSelf':len(own),'strictSelfSHA':ah(own)}
def contact(S,c,P,F,travel):
 A=S.cross_exact(P,F,c['hostP'],c['hostF'])
 k=(P[F].mean(1)-c['C'])@c['L'][1]*1000
 off=A[k[A[:,0]]>.15*travel]
 def ids(a):return sorted({tuple(c['hostIDs'][int(i)])for i in a[:,1]})
 return {'pairOccurrences':len(A),'offRootPairOccurrences':len(off),'stableHostFaceIDs':ids(A),'stableOffRootHostFaceIDs':ids(off),'rawPairSHA256':ah(A)}
def subsample(P,F,n=1024):
 # Deterministic equal-area-stratified surface sample; same 1024 points per shape despite different tessellation.
 T=P[F];A=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2
 assert np.all(A>0) and A.sum()>0
 cdf=np.cumsum(A)/A.sum();r=(np.arange(n)+.5)/n;ids=np.minimum(np.searchsorted(cdf,r),len(A)-1)
 j=np.arange(n)+.5;u=(j*.6180339887498949)%1;v=(j*.4142135623730950)%1;a=np.sqrt(u)
 w=np.c_[1-a,a*(1-v),a*v]
 return np.einsum('ij,ijk->ik',w,T[ids])
def surface(S,SP,SF,P,F):
 SA=subsample(SP,SF);B=subsample(P,F)
 a=np.array([S.near(q,P[F])[0]*1000 for q in SA]);b=np.array([S.near(q,SP[SF])[0]*1000 for q in B]);x=np.r_[a,b]
 return {'samplesPerShape':len(a),'sourceToCandidateRMSMM':float(np.sqrt(np.mean(a*a))),'candidateToSourceRMSMM':float(np.sqrt(np.mean(b*b))),'symmetricRMSMM':float(np.sqrt(np.mean(x*x))),'symmetricMeanMM':float(x.mean()),'symmetricP95MM':float(np.percentile(x,95)),'sampledMaxMM':float(x.max())}
def sections(P,F,L,C,y):
 T=((P-C)@L.T*1000)[F];out=[]
 for t in T:
  pts=[]
  for i,j in ((0,1),(1,2),(2,0)):
   a,b=t[i],t[j];d=b[1]-a[1]
   if abs(d)>1e-12 and min(a[1],b[1])-1e-9<=y<=max(a[1],b[1])+1e-9:
    x=a+(b-a)*((y-a[1])/d)
    if not any(np.linalg.norm(x-z)<1e-7 for z in pts):pts.append(x)
  if len(pts)==2 and np.linalg.norm(pts[1]-pts[0])>1e-8:out.append(np.array(pts)[:,[0,2]])
 return np.array(out).reshape(-1,2,2)
def segdist(P,S):
 a,b=S[:,0],S[:,1];u=b-a;den=(u*u).sum(1);res=[]
 for q in P:
  w=np.clip(((q-a)*u).sum(1)/den,0,1);res.append(np.linalg.norm(q-a-w[:,None]*u,axis=1).min())
 return np.array(res)
def sectionerror(A,B):
 if min(len(A),len(B))==0:return None
 t=(np.arange(8)+.5)/8
 pa=(A[:,0,None]+(A[:,1]-A[:,0])[:,None]*t[None,:,None]).reshape(-1,2)
 pb=(B[:,0,None]+(B[:,1]-B[:,0])[:,None]*t[None,:,None]).reshape(-1,2)
 e=np.r_[segdist(pa,B),segdist(pb,A)]
 return {'meanMM':float(e.mean()),'p95MM':float(np.percentile(e,95))}
def iou(a,b):
 n=(a|b).sum();return float((a&b).sum()/n)if n else None
def maskerr(a,b):
 aa=a&~binary_erosion(a);bb=b&~binary_erosion(b)
 if not aa.any()or not bb.any():return None
 x=np.r_[distance_transform_edt(~bb)[aa],distance_transform_edt(~aa)[bb]]
 return {'meanPx':float(x.mean()),'p95Px':float(np.percentile(x,95))}
def color(S,P,F,hit,cam,n):
 im=S.clay(P,F,hit,cam);m=(hit>=0)&(hit<n);im[m]=(im[m].astype(float)*[.80,.91,1.12]).clip(0,255).astype(np.uint8);return im
def board(c,shapes,imgs,res):
 names=('native','dense','uniform','adaptive');W=258;H=258
 B=Image.new('RGB',(4*W,4*(H+22)+60),(246,246,248));dr=ImageDraw.Draw(B)
 fp='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
 font=ImageFont.truetype(fp,17)if Path(fp).exists()else ImageFont.load_default();small=ImageFont.truetype(fp,13)if Path(fp).exists()else ImageFont.load_default()
 for j,n in enumerate(names):dr.text((j*W+7,6),n+' / '+str(len(shapes[n][1]))+'T',font=font,fill=(15,15,20))
 roster=[(0,'isolated','Fresh root yaw22.5/elev18, isolated clay'),(0,'assembled','Same actual held view, winner owner blue'),(3,'assembled','Fresh global yaw55/elev−15, actual owner'),(3,'wire','Same fresh global view, actual projected mesh edges')]
 for i,(k,kind,label)in enumerate(roster):
  y=32+i*(H+22);dr.text((7,y),label,font=small,fill=(10,10,15))
  for j,n in enumerate(names):
   im=Image.fromarray(imgs[(k,n,kind)]).resize((W,H),Image.Resampling.LANCZOS);B.paste(im,(j*W,y+19))
 B.save(D/'actual-held-board.jpg',quality=91)
def main():
 t=time.monotonic();lock=verify_lock();f=rd(D/'candidate-freeze.json');r=rd(D/'fit-result.json');o=rd(D/'observed-point-table.json');tab=rd(D/'fitted-point-table.json')
 assert f['preregSHA256']==lock and f['fitResultSHA256']==sha(D/'fit-result.json')and f['observedPointTableSHA256']==sha(D/'observed-point-table.json')and f['fittedTableSHA256']==sha(D/'fitted-point-table.json')and f['sameK'] and not f['truthAccessedInFit']
 world=np.array(tab['denseRowsWorldFloat32'],dtype='<f4');shapes={}
 for name,v in f['candidates'].items():
  P,I=mesh_from_world_rows(world,v['rowIDs']);assert ah(P)==v['physicalP_SHA256'] and ah(I)==v['physicalI_SHA256']
  shapes[name]=(P.astype(float),I.astype(int),np.arange(7))
 # Only now decode evaluator source/native context and acquire new held native views.
 S,c,old=native();Psrc,Fsrc=c['P'],c['I'];shapes={'native':(Psrc,Fsrc,c['root']),**shapes}
 phys={};srcHost=srcOff=None;travel=o['commonTravelMM'];srctip=Psrc[c['layers']==10][0]
 for a,(P,F,rr)in shapes.items():
  topo=topology(S,P,F);ct=contact(S,c,P,F,travel)
  rec={'topology':topo,'contact':ct}
  if a=='native':srcHost={tuple(x)for x in ct['stableHostFaceIDs']};srcOff={tuple(x)for x in ct['stableOffRootHostFaceIDs']}
  else:
   new=sorted({tuple(x)for x in ct['stableHostFaceIDs']}-srcHost);off=sorted({tuple(x)for x in ct['stableOffRootHostFaceIDs']}-srcOff)
   ct.update({'newStableHostFaceIDs':new,'newStableOffRootHostFaceIDs':off,'newHostCount':len(new),'newOffRootCount':len(off)})
   rec.update({'rootMaxErrorMM':float(np.linalg.norm(P[rr]-c['rootP'],axis=1).max()*1000),'tipErrorMM':float(np.linalg.norm(P[-1]-srctip)*1000),'nativeSurface':surface(S,Psrc,Fsrc,P,F),'sections':[{'longitudinalMM':float(y),'error':sectionerror(sections(Psrc,Fsrc,c['L'],c['C'],y),sections(P,F,c['L'],c['C'],y))} for y in travel*np.array([.20,.35,.50,.65,.80])]})
  phys[a]=rec;print(a,'T',len(F),'own',topo['isolatedStrictSelf'],'pairs',ct['pairOccurrences'],'new',ct.get('newHostCount'),flush=True)
 held=[];imgs={}
 for idx,(fam,y,p)in enumerate(HELD):
  cam=(S.root_cam if fam=='root'else S.glob_cam)(c,y,p);m={};rec={'family':fam,'yaw':y,'pitch':p,'camera':cam.describe(),'metrics':{}}
  for a,(P,F,rr)in shapes.items():
   q=dict(c,P=P,I=F);h,_=S.isolated(q,cam);ha,_,Pa,Fa=S.assembled(q,cam);m[a]=(h>=0,(ha>=0)&(ha<len(F)))
   if idx in (0,3):
    imgs[(idx,a,'isolated')]=S.clay(P,F,h,cam);imgs[(idx,a,'assembled')]=color(S,Pa,Fa,ha,cam,len(F))
    im=Image.fromarray(imgs[(idx,a,'assembled')]);dr=ImageDraw.Draw(im);v=cam(P);E=np.unique(np.sort(F[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    for i,j in E:dr.line(tuple(v[[i,j],:2].ravel()),fill=(24,60,108),width=1)
    imgs[(idx,a,'wire')]=np.asarray(im)
  base=m['native'];rec['nativeIsolatedPixels']=int(base[0].sum());rec['nativeOwnerPixels']=int(base[1].sum());rec['nativeIsolatedClipped']=bool(base[0][0].any()or base[0][-1].any()or base[0][:,0].any()or base[0][:,-1].any())
  rec['ownerVisibilityQualified']=int(base[1].sum())>=100
  for a in ('dense','uniform','adaptive'):
   rec['metrics'][a]={'isolatedIoU':iou(base[0],m[a][0]),'assembledOwnerIoU':iou(base[1],m[a][1]),'isolatedBoundary':maskerr(base[0],m[a][0]),'ownerBoundary':maskerr(base[1],m[a][1]),'candidateOwnerPixels':int(m[a][1].sum())}
  held.append(rec)
 vis=sum(v['ownerVisibilityQualified']for v in held);agg={}
 for a in ('dense','uniform','adaptive'):
  t0=phys[a]['topology'];z=phys[a]['contact'];s=phys[a]['nativeSurface']
  iso=float(np.mean([v['metrics'][a]['isolatedIoU']for v in held]));own=float(np.mean([v['metrics'][a]['assembledOwnerIoU']for v in held if v['ownerVisibilityQualified']]))if vis else None
  g={'solverConvergedAndTrainRMSE<=1.5mm':bool(r['converged'] and r['trainRMSEMM']<=1.5),'exactRootAndTrueOpenOrientedNondegenerateNoSelf':bool(f['candidates'][a]['actualRootFloat32Exact'] and phys[a]['rootMaxErrorMM']<.001 and t0['Euler']==1 and t0['validSingleSevenEdgeBoundary'] and t0['components']==1 and t0['sameDirected']==t0['nonmanifold']==t0['degenerate']==t0['isolatedStrictSelf']==0),'nativeSurfaceP95<=2mm':s['symmetricP95MM']<=2,'nativeTip<=2mm':phys[a]['tipErrorMM']<=2,'heldIsolatedMean>=.90AndNoSourceClip':bool(iso>=.90 and not any(v['nativeIsolatedClipped']for v in held)),'heldOwnerMean>=.90AndAtLeast3Qualified':bool(own is not None and own>=.90 and vis>=3),'noNewStableHostOrOffRootFaceIDs':z['newHostCount']==z['newOffRootCount']==0}
  agg[a]={'heldIsolatedMeanIoU':iso,'heldAssembledOwnerMeanIoU':own,'nativeP95MM':s['symmetricP95MM'],'absGates':g,'absPassed':sum(g.values()),'absTotal':len(g)}
 A,B,D0=agg['uniform'],agg['adaptive'],agg['dense'];u,b=f['candidates']['uniform'],f['candidates']['adaptive']
 def noninfer(q,z,tol):return q is not None and z is not None and q>=z-tol
 rel={'sameKAndOutputTAndAtLeast50pctReduction':bool(u['T']==b['T'] and u['rowCount']==b['rowCount'] and b['rowCount']<=45),
 'adaptiveSampledDeviation<=.35AndAtLeast25pctBelowUniform':bool(b['maxSampledDenseRowDeviationMM']<=TOL+1e-9 and u['maxSampledDenseRowDeviationMM']>1e-9 and b['maxSampledDenseRowDeviationMM']<=.75*u['maxSampledDenseRowDeviationMM']),
 'adaptiveHeldSourceNoninferiorToDense':bool(noninfer(B['heldIsolatedMeanIoU'],D0['heldIsolatedMeanIoU'],.01)and noninfer(B['heldAssembledOwnerMeanIoU'],D0['heldAssembledOwnerMeanIoU'],.01)and B['nativeP95MM']<=D0['nativeP95MM']+.35),
 'adaptiveHeldSourceNoninferiorToSameBudgetUniform':bool(noninfer(B['heldIsolatedMeanIoU'],A['heldIsolatedMeanIoU'],.005)and noninfer(B['heldAssembledOwnerMeanIoU'],A['heldAssembledOwnerMeanIoU'],.005)and B['nativeP95MM']<=A['nativeP95MM']+.1),
 'adaptiveNoNewStableHostOrOffRootIDs':bool(phys['adaptive']['contact']['newHostCount']==phys['adaptive']['contact']['newOffRootCount']==0)}
 result={'preregSHA256':lock,'candidateFreezeSHA256':sha(D/'candidate-freeze.json'),'sourceSHA256':sha(SOURCE/'Akane-PC1.1-author.fbx'),'actualSourceNativeP_SHA':old['sourceP_SHA'],'actualSourceNativeI_SHA':old['sourceI_SHA'],'nativeSourceComplexity':'Actual 71V/133T, 10 physical 7-point rows + one apex. Dense90 is generated functional oversampling, not source native simplification.','physical':phys,'held':held,'heldOwnerQualifiedViews':vis,'absolute':agg,'comparativeGates':rel,'comparativePassed':sum(rel.values()),'comparativeTotal':len(rel),'strictAcceptance':all(B['absGates'].values())and all(rel.values()),'scope':'Actual short accent only, historical source known; newly fixed held cameras not used by fitting. Visible mask intervals not material correspondences. Rest native shape and strict proper crossing diagnostic only; no continuous CCD, texture, motion, whole hairstyle, art or author numeric replication.','evaluationSeconds':time.monotonic()-t,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 board(c,shapes,imgs,result);result['actualBoardSHA256']=sha(D/'actual-held-board.jpg')
 print('RESULT',wr('result.json',result),'absolute',[(a,v['absPassed'])for a,v in agg.items()],'comparative',sum(rel.values()),'scope',result['strictAcceptance'],flush=True)
if __name__=='__main__':main()
