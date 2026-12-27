"""True source-only held evaluator; never imported by solver."""
from pathlib import Path
import numpy as np,json,hashlib,sys,math
from PIL import Image,ImageDraw,ImageFont
from collections import Counter,defaultdict
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
from photometry import camera,render,color,normals,HELD,SIZE
from cluster_ribbon import geometry,unpack,M
D=Path(__file__).parent;sys.path.insert(0,str(D.parent/'q3-real-v1'))
from raster import private_local
sys.path.insert(0,__import__('os').environ['ANIMAKER_QA_DIR'])
from strict_crossing_gate import exact
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source_cut():
 P,F=private_local(D.parent/'private-tail-source.npz');cut=-.08;V=[];G=[];cache={}
 def add(q):
  key=tuple(np.round(q,10))
  if key not in cache:cache[key]=len(V);V.append(q)
  return cache[key]
 for f in F:
  poly=P[f];r=[]
  for a,b in zip(poly,np.roll(poly,-1,axis=0)):
   da,db=cut-a[1],cut-b[1]
   if da>=0:r.append(a)
   if da*db<0:
    q=a+da/(da-db)*(b-a);q[1]=cut;r.append(q)
  if len(r)<3:continue
  for i in range(1,len(r)-1):
   q=np.array([r[0],r[i],r[i+1]])
   if np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))>1e-11:
    ids=list(map(add,q))
    if len(set(ids))==3:G.append(ids)
 return np.asarray(V),np.asarray(G,np.int32)
def gapmask(m):
 a=np.zeros_like(m,bool)
 for i,v in enumerate(m):
  q=np.flatnonzero(v)
  if len(q):a[i,q[0]:q[-1]+1]=True
 return a&~m
def join(items):
 p=[];f=[];labels=[];off=0
 for i,(P,F)in enumerate(items):
  p.append(P);f.append(F+off);labels.extend([i]*len(F));off+=len(P)
 return np.concatenate(p),np.concatenate(f),np.asarray(labels)
def topology(P,F,strict=True):
 e=Counter(tuple(sorted([int(a),int(b)]))for f in F for a,b in zip(f,np.roll(f,-1)));di=Counter((int(a),int(b))for f in F for a,b in zip(f,np.roll(f,-1)));ee=np.array(list(e));g=coo_matrix((np.ones(len(ee)),(ee[:,0],ee[:,1])),shape=(len(P),len(P))).tocsr();n,l=connected_components(g,directed=False)
 boundary=[q for q,k in e.items()if k==1];bg=defaultdict(set)
 for a,b in boundary:bg[a].add(b);bg[b].add(a)
 seen=set();nc=0
 for a in bg:
  if a in seen:continue
  q=[a];seen.add(a);nc+=1
  while q:
   v=q.pop()
   for u in bg[v]:
    if u not in seen:q.append(u);seen.add(u)
 T=P[F];area=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2
 return dict(V=len(P),T=len(F),components=int(n),Euler=len(P)-len(e)+len(F),unused=len(P)-len(np.unique(F)),boundaryEdges=len(boundary),boundaryComponents=nc,boundaryAllDegree2=all(len(x)==2 for x in bg.values()),boundaryExactlyRoot=set(bg)==set(range(M)),nonManifold=sum(k>2 for k in e.values()),badWinding=sum(k==2 and di[a,b]!=di[b,a] for (a,b),k in e.items()),finite=bool(np.isfinite(P).all()),degenerate=int((area<1e-12).sum()),minArea=float(area.min()),strictCrossingPairs=len(exact(P,F,np.ones(len(F),bool)))if strict else None,tipIncidence=int(np.isin(F,len(P)-1).any(1).sum()))
def sample(P,F):
 rng=np.random.default_rng(421);t=P[F];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;t=t[rng.choice(len(t),10000,p=a/a.sum())];u=np.sqrt(rng.random(10000));v=rng.random(10000)
 return (1-u[:,None])*t[:,0]+(u*(1-v))[:,None]*t[:,1]+(u*v)[:,None]*t[:,2]
def frame(d):
 return dict(maxTurn=float(d['turn'].max()),p95Turn=float(np.percentile(d['turn'],95)),maxRoll=float(np.degrees(np.abs(np.diff(d['roll']))).max()),minWidthDot=float(np.sum(d['axisW'][:-1]*d['axisW'][1:],axis=1).min()),kw=float(d['curvatureWidth'].max()),positive=bool(np.all(d['width'][:-1]>0)),tailMonotone=bool(np.all(np.diff(d['width'][np.linspace(0,1,len(d['width']))>=.85])<=1e-12)),tipWidth=float(d['width'][-1]),finite=all(np.isfinite(d[k]).all()for k in d))
def shape_gate(P,F,r):
 K,N=r['K'],r['N'];x=np.asarray(r['params']);q,j,d=geometry(x,K,N,r['y0'],r['y1'],detail=True);assert np.array_equal(P,q)and np.array_equal(F,j)
 _,_,fine=geometry(x,K,N,r['y0'],r['y1'],np.linspace(0,1,41),True);c=frame(d);f=frame(fine);n=normals(P,F)[:-1].reshape(N-1,M,3)
 turn=np.degrees(np.arccos(np.clip((n[:-1]*n[1:]).sum(-1),-1,1)))[:-2];rough=dict(max=float(turn.max()),p95=float(np.percentile(turn,95)))
 t=topology(P,F);top=t['components']==1 and t['Euler']==1 and t['boundaryEdges']==M and t['boundaryComponents']==1 and t['boundaryAllDegree2']and t['boundaryExactlyRoot']and t['tipIncidence']==M and t['finite'] and not any(t[k]for k in ['unused','nonManifold','badWinding','degenerate','strictCrossingPairs'])
 cont=c['maxTurn']<=30 and c['maxRoll']<=35 and c['minWidthDot']>=math.cos(math.radians(55))and f['maxTurn']<=15 and f['p95Turn']<=10 and f['maxRoll']<=18 and f['minWidthDot']>=math.cos(math.radians(45))and f['kw']<=.85 and f['positive']and f['tailMonotone']and f['tipWidth']==0 and f['finite']
 return dict(track=r['track'],topology=t,actual=c,fine41=f,roughness=rough,topologyPass=top,continuityPass=cont,roughnessPass=rough['max']<=55 and rough['p95']<=25,centerRoot=d['center'][0].tolist(),ringCenter=P[:M].mean(0).tolist(),rootPlaneMax=float(np.max(np.abs(P[:M,1]-r['y0']))))
def nearest_point_triangle(p,P,F):
 T=P[F];a=T[:,0];u=T[:,1]-a;v=T[:,2]-a;w=p-a
 uv=(u*v).sum(1);uu=(u*u).sum(1);vv=(v*v).sum(1);wu=(w*u).sum(1);wv=(w*v).sum(1);den=uu*vv-uv*uv
 b=(wu*vv-wv*uv)/np.maximum(den,1e-30);c=(wv*uu-wu*uv)/np.maximum(den,1e-30)
 q=a+b[:,None]*u+c[:,None]*v;dist=np.linalg.norm(q-p,axis=1);dist[(b<0)|(c<0)|(b+c>1)]=np.inf
 for j,k in [(0,1),(1,2),(2,0)]:
  a=T[:,j];u=T[:,k]-a;s=np.clip(((p-a)*u).sum(1)/np.maximum((u*u).sum(1),1e-30),0,1);q=a+s[:,None]*u;dist=np.minimum(dist,np.linalg.norm(q-p,axis=1))
 return float(dist.min())
def assembly(items,records):
 P,F,lab=join(items);bad=exact(P,F,np.ones(len(F),bool));rootAllowed=[];free=[];self=[];counts={}
 for a,b in bad:
  i,j=sorted([int(lab[a]),int(lab[b])]);key=f'{i}-{j}';counts[key]=counts.get(key,0)+1
  if i==j:self.append([int(a),int(b)]);continue
  if (i,j)==(0,4):
   ch=a if lab[a]==4 else b;v=P[F[ch],1]
   if v.min()>=-.155 and v.max()<=-.146:rootAllowed.append([int(a),int(b)]);continue
  free.append([int(a),int(b)])
 sg=[shape_gate(P,F,r)for (P,F),r in zip(items,records)]
 roots=np.array([r['rootObserved']for r in records[:4]]);actual=np.array([sg[i]['centerRoot']for i in range(4)])[:,[0,2]];cent=np.array([sg[i]['ringCenter']for i in range(4)])[:,[0,2]];rr,cc=linear_sum_assignment(np.linalg.norm(cent[:,None,:]-roots[None,:,:],axis=-1));order=np.array_equal(rr,cc)
 anchor=nearest_point_triangle(np.asarray(sg[4]['centerRoot']),*items[0])
 return dict(shape=sg,totalV=len(P),totalT=len(F),strictTotal=len(bad),selfPairs=len(self),allowedDeclaredRootPairs=len(rootAllowed),freePairs=len(free),byPair=counts,rootOrder=bool(order),rootCenterDeviation=float(np.linalg.norm(roots-actual,axis=1).max()),rootRingCenterDeviation=float(np.linalg.norm(roots-cent,axis=1).max()),rootPlaneMax=max(sg[i]['rootPlaneMax']for i in range(4)),rootFourContactPairs=sum(v for k,v in counts.items()if all(int(x)<4 for x in k.split('-'))),childRootCenterParentDistance=anchor,allIndividualPass=all(q['topologyPass']and q['continuityPass']and q['roughnessPass']for q in sg))
def main():
 fz=json.loads((D/'candidate/frozen.json').read_text());S,G=source_cut();ss=sample(S,G);meshes={};result={}
 for name in ['assembled-before','final-joint']:
  fn=D/f'candidate/{name}.npz';ctrl=D/f'candidate/{name}-controls.json';assert sha(fn)==fz[name]['mesh'] and sha(ctrl)==fz[name]['controls']
  a=np.load(fn);records=json.loads(ctrl.read_text());items=[(a[f'P{i}'],a[f'F{i}'])for i in range(len(records))];P,F,_=join(items);meshes[name]=(P,F);cs=sample(P,F);d1=cKDTree(cs).query(ss)[0];d2=cKDTree(ss).query(cs)[0]
  result[name]=dict(geometry=assembly(items,records),surfaceRMS=float(np.sqrt((np.mean(d1*d1)+np.mean(d2*d2))/2)),held=[])
 rows={n:[[],[]]for n in ['source']+list(meshes)}
 for ang in HELD:
  cam=camera(*ang);sm,sd,sn=render(S,G,cam);gap=gapmask(sm)
  rows['source'][0].append(color(sm,sn,[-.45,.65,.85]));rows['source'][1].append(color(sm,sn,[.55,-.35,.85],base=(195,195,195)))
  for n,(P,F)in meshes.items():
   m,depth,no=render(P,F,cam);inter=m&sm;rows[n][0].append(color(m,no,[-.45,.65,.85]));rows[n][1].append(color(m,no,[.55,-.35,.85],base=(195,195,195)))
   result[n]['held'].append(dict(yaw=ang[0],pitch=ang[1],IoU=float(inter.sum()/(m|sm).sum()),gapSourcePixels=int(gap.sum()),gapFalseFill=int((gap&m).sum()),depthMAE=float(np.abs(depth[inter]-sd[inter]).mean()),sharedPixels=int(inter.sum())))
 for n,r in result.items():
  r['meanIoU']=float(np.mean([v['IoU']for v in r['held']]));r['minIoU']=min(v['IoU']for v in r['held']);r['meanDepthMAE']=float(np.mean([v['depthMAE']for v in r['held']]));r['gapPixels']=sum(v['gapSourcePixels']for v in r['held']);r['gapFill']=sum(v['gapFalseFill']for v in r['held'])
 a,b=result['assembled-before'],result['final-joint'];g=b['geometry']
 gate=dict(heldIoU=b['meanIoU']>=.82 and b['minIoU']>=.70,negativeSpace=b['gapFill']<=.5*b['gapPixels'] if b['gapPixels']>=40 else None,absoluteShape=b['meanDepthMAE']<=.006 and b['surfaceRMS']<=.004,nonRegression=b['meanIoU']>=a['meanIoU']-.01 and b['meanDepthMAE']<=1.1*a['meanDepthMAE']and b['surfaceRMS']<=1.1*a['surfaceRMS'],individual=g['allIndividualPass'],rootOrder=g['rootOrder']and g['rootCenterDeviation']<=.003 and g['rootPlaneMax']<1e-9 and g['rootFourContactPairs']==0,childAttachment=g['childRootCenterParentDistance']<=.003,freeContact=g['selfPairs']==0 and g['freePairs']==0)
 out=dict(scope='actual whole lower cut cluster; five image-observed path proposals, unresolved fragments included in truth',sourceTopology=topology(S,G),results=result,gate=gate,numericPass=all(v is True for k,v in gate.items()if k!='negativeSpace') and gate['negativeSpace']is not False,visualGate='pending independent actual visual review',frozen=fz)
 (D/'evaluation/result.json').write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=1))
 board=Image.new('RGB',(6*SIZE+140,6*SIZE+50),'white');d=ImageDraw.Draw(board);font=ImageFont.truetype('DejaVuSans.ttf',18);names=['source','assembled-before','final-joint']
 d.text((5,4),'Actual full lower cluster source / individual assembled / joint smooth assembly | held true cameras; common two lights',font=font,fill='black')
 for i,ang in enumerate(HELD):
  x=140+i*SIZE;d.text((x+8,28),f'{ang[0]}° / {ang[1]}°',font=font,fill='black')
  for k in range(2):
   for j,n in enumerate(names):board.paste(Image.fromarray(rows[n][k][i]),(x,50+(k*3+j)*SIZE))
 for k in range(2):
  for j,n in enumerate(names):d.text((5,50+(k*3+j)*SIZE+SIZE//2),n+(' counter'if k else ''),font=font,fill='black')
 board.save(D/'evaluation/actual-held-private.jpg',quality=92)
 # Save no source geometry; source cut digest of raw P/I only for replay verification.
if __name__=='__main__':main()
