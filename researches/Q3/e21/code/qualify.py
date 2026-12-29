"""Acquire first-view actual silhouettes and source qualification; true interior stays private."""
from pathlib import Path
import sys,os,hashlib,json,collections,time,ast
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']).resolve(strict=True);E=R/'researches/Q3/e13';sys.path[:0]=[str(E),str(R/'base/qa')]
os.environ['ANIMAKE_AKANE_PATCH']=str(Path(os.environ['ANIMAKE_AKANE_PATCH']).resolve(strict=True))
from donor_probe import patch_assets,mesh_data
from render_views import Camera,raster,clay,visible_edges
from strict_crossing_gate import exact,cross_exact
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=ast.parse((E/'audit.py').read_text());need={'union','dense','vertex_groups','edge_groups'}
exec(compile(ast.Module(body=[f for f in s.body if isinstance(f,ast.FunctionDef)and f.name in need],type_ignores=[]),'sourcecomponent','exec'))
def topology(P,T):
 ed=collections.defaultdict(list)
 for i,t in enumerate(T):
  for a,b in zip(t,np.roll(t,-1)):ed[tuple(sorted((int(a),int(b))))].append(int(a)<int(b))
 Q=P[T];a=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0])
 return {'V':len(P),'T':len(T),'boundaryEdges':sum(len(x)==1 for x in ed.values()),'nonmanifoldEdges':sum(len(x)>2 for x in ed.values()),'sameDirected':sum(len(x)==2 and x[0]==x[1] for x in ed.values()),'Euler':len(P)-len(ed)+len(T),'degenerate':int((np.linalg.norm(a,axis=1)<1e-12).sum()),'signedVolumeM3':float(np.einsum('ij,ij->i',Q[:,0],np.cross(Q[:,1],Q[:,2])).sum()/6),'strictSelf':len(exact(P.astype(float),T,np.ones(len(T),bool)))}
def subset(P,T):
 u=np.unique(T);return P[u],np.searchsorted(u,T)
def row_interval(a):
 ids=np.flatnonzero(a)
 return (int(ids[0]),int(ids[-1]+1),int(1+np.sum(np.diff(ids)>1)))if len(ids)else None
if __name__=='__main__':
 st=time.monotonic();assert sha(os.environ['ANIMAKE_AKANE_PATCH'])=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
 raw=patch_assets()[0]['PC_akane.fbx'];assert hashlib.sha256(raw).hexdigest()=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
 G=mesh_data(raw);names=['Hair_ahoge','Hair_front','Hair_side','Hair_back'];Ps=[];Ts=[];NN=[];off=0
 for k,n in enumerate(names):
  p,t=G[n]['P'],G[n]['T'];Ps.append(p);Ts.append(t+off);NN.extend([k]*len(t));off+=len(p)
 P=np.vstack(Ps);T=np.vstack(Ts);W=dense(union(len(P),cKDTree(P).query_pairs(1e-7,output_type='ndarray')));L=vertex_groups(W[T],int(W.max()+1));assert len(T)==9647 and len(np.unique(L))==20
 # Hair_front seven raw indexed edge-disjoint closed shells sharing one actual native crown coordinate.
 front=np.asarray(NN)==1;fl,_=edge_groups(T[front]);assert len(np.unique(fl))==7
 sets=[set(T[front][fl==i].ravel())for i in range(7)];common=set.intersection(*sets);assert len(common)==1 and all(len(sets[i]&sets[j])==1 for i in range(7)for j in range(i+1,7))
 labels=np.array(['hair-'+str(x+1)for x in L],dtype='U32');labels[front]=np.array(['front-edge-'+str(x+1)for x in fl])
 # Actual source mesh context, not inferred. Full separate native body/face models retained as second contact category.
 host_names=[k for k in G if k not in names];hp=[];ht=[];hn=[];off=0
 for k in host_names:
  p,t=G[k]['P'],G[k]['T'];hp.append(p);ht.append(t+off);hn.extend([k]*len(t));off+=len(p)
 H,HI=np.vstack(hp),np.vstack(ht);print('Native source objects',[(k,len(G[k]['T']))for k in G],flush=True)
 # Source truth arrays only under private evaluation directory. Fitter uses JSON solely.
 private=D/'private-truth';private.mkdir(exist_ok=True,mode=0o700);obs=D/'observations';obs.mkdir(exist_ok=True)
 np.savez(private/'context.npz',P=P,I=T,labels=labels,H=H,HI=HI,hostTriangleObject=np.asarray(hn))
 out=[];src=[];s=512;candidates=[(1,266,'front-edge-1','high'),(4,266,'front-edge-4','high'),(5,322,'front-edge-5','high')]
 for mid,nt,name,root in candidates:
  select=labels==name;t=T[select];q,i=subset(P,t);assert len(i)==nt and len(q)==len(np.unique(W[np.unique(t)])),'source raw/welded mismatch, report before fit'
  geom=topology(q,i);center=(q.min(0)+q.max(0))/2;span=float(np.ptp(q,axis=0).max()*1.2);scale=s/span
  geogate=geom['Euler']==2 and geom['boundaryEdges']==0 and geom['nonmanifoldEdges']==0 and geom['sameDirected']==0 and geom['degenerate']==0 and geom['signedVolumeM3']>0 and geom['strictSelf']==0
  np.savez(private/f'{name}.npz',P=q,I=i)
  cams=[Camera(center,span,y,0,(s,s)) for y in (0,90)];masks=[];files={}
  for c in cams:
   h,b,d=raster(c(q),i,c.size,one_sided=False);m=h>=0;masks.append(m);im=clay(q,i,h,c);Image.fromarray(im).save(obs/f'{name}-y{int(c.yaw)}-clay.png');Image.fromarray(m.astype(np.uint8)*255).save(obs/f'{name}-y{int(c.yaw)}-mask.png')
   for k in ['clay','mask']:
    pp=obs/f'{name}-y{int(c.yaw)}-{k}.png';files[pp.name]=sha(pp)
  ma,mb=masks;both=np.flatnonzero(ma.any(1)&mb.any(1));rowA=[row_interval(a) for a in ma];rowB=[row_interval(a) for a in mb];good=np.array([r for r in both if rowA[r][2]==rowB[r][2]==1]);lo,hi=int(both[0]),int(both[-1]);valid_frac=len(good)/(hi-lo+1)
  nominal=np.linspace(lo,hi,11);stations=[];matched=[]
  for y in nominal:
   if len(good)==0:break
   yy=int(good[np.argmin(abs(good-y))]);dist=abs(yy-y)
   if dist>2:break
   A,B=rowA[yy],rowB[yy];assert A[2]==B[2]==1
   x=center[0]+((A[0]+A[1])*.5-s/2)/scale
   z=center[2]-((B[0]+B[1])*.5-s/2)/scale
   cy=center[1]-(yy+.5-s/2)/scale
   stations.append([float(x),float(cy),float(z),float((A[1]-A[0])*.5/scale),float((B[1]-B[0])*.5/scale)])
   matched.append({'row':yy,'nominalRow':float(y),'rowDeltaPx':float(dist),'frontInterval':list(A[:2]),'sideInterval':list(B[:2])})
  station_ok=len(stations)==11 and len(set(z['row']for z in matched))==11
  if root=='low':stations.reverse();matched.reverse()
  # Observed two-view reconstructed center bend from 11 y-aligned silhouettes only.
  bend=None
  if station_ok:
   ds=np.diff(np.asarray(stations)[:,:3],axis=0);norm=np.linalg.norm(ds,axis=1);unit=ds/norm[:,None];bend={'maxConsecutiveTurnDeg':float(np.max(np.degrees(np.arccos(np.clip((unit[:-1]*unit[1:]).sum(1),-1,1))))),'guideArcM':float(norm.sum()),'endDistanceM':float(np.linalg.norm(np.asarray(stations[-1][:3])-stations[0][:3]))}
  rowgate=hi-lo+1>=80 and valid_frac>=.90 and station_ok
  rec={'name':name,'nativeEdgeID':mid,'nativeT':nt,'rootEnd':root,'cameras':[c.describe()for c in cams],'sourceRasterHashes':files,'jointVerticalRows':hi-lo+1,'singleIntervalRows':len(good),'singleIntervalFraction':valid_frac,'frontMultiRunRows':sum(rowA[r] is not None and rowA[r][2]>1 for r in both),'sideMultiRunRows':sum(rowB[r] is not None and rowB[r][2]>1 for r in both),'rowCorrespondenceGate':bool(rowgate),'sourcePhysicalGate':bool(geogate),'eligible':bool(rowgate and geogate),'stations':stations,'rowPairs':matched,'observedGuideBend':bend}
  out.append(rec);src.append({'name':name,'nativeEdgeID':mid,'meshNames':sorted(set(names[NN[j]]for j in np.flatnonzero(select))),'sourceGeometry':geom,'privateTruthSha':sha(private/f'{name}.npz')});print(rec['name'],rec['eligible'],rec['jointVerticalRows'],rec['singleIntervalFraction'],rec['observedGuideBend'],geom,flush=True)
 (obs/'observed-controls.json').write_text(json.dumps({'sourceScope':'actual orthographic isolated silhouette 2D observations only','widthFloorM':.00025,'locks':out},indent=2)+'\n')
 (D/'qualification-receipt.json').write_text(json.dumps({'exactOriginalSourceSHA':hashlib.sha256(raw).hexdigest(),'sourceContextSHA':sha(private/'context.npz'),'sourceLockTruth':src,'sourceObservationSHA':sha(obs/'observed-controls.json'),'nativeHairTriangles':len(T),'nativeHairComponents':len(np.unique(L)),'frontEdgeIslands':7,'frontSharedCrownRawVertexCount':len(common),'selectedSourceLabels':list(labels[np.array([np.flatnonzero(labels==name)[0]for _,_,name,_ in candidates])]),'nonHairObjectNames':host_names,'qualificationSeconds':time.monotonic()-st,'eligible':[x['name']for x in out if x['eligible']]},indent=2)+'\n')
 font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,22);sm=ImageFont.truetype(font,14);S=300;board=Image.new('RGB',(3*S,2*(S+22)+65),'#eeeae2');draw=ImageDraw.Draw(board);draw.text((8,5),'Actual fresh Akane front lock observations | paired orthographic rows',font=F,fill='#25435a');draw.text((8,33),'Measured visible interval midpoints only; no true internal geometry used to infer guides.',font=sm,fill='#25435a')
 for j,rec in enumerate(out):
  for k,y in enumerate((0,90)):
   im=Image.open(obs/f'{rec["name"]}-y{y}-clay.png').convert('RGB');dr=ImageDraw.Draw(im)
   for z in rec['rowPairs']:
    a,b=z['frontInterval']if k==0 else z['sideInterval'];yy=z['row'];dr.line((a,yy,b,yy),fill='#cc3544',width=2);xx=(a+b)*.5;dr.ellipse((xx-2,yy-2,xx+2,yy+2),fill='#2e75b6')
   yy=65+k*(S+22);board.paste(im.resize((S,S)),(j*S,yy));draw.text((j*S+4,yy+S+4),f'{rec["name"]} | y{y} | eligible={rec["eligible"]}',font=sm,fill='#25435a')
 board.save(D/'actual-two-view-observations.jpg',quality=93)
