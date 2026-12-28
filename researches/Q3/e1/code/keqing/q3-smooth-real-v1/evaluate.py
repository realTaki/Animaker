from pathlib import Path
import numpy as np,json,hashlib,sys,math
from PIL import Image,ImageDraw,ImageFont
from collections import Counter,defaultdict
D=Path(__file__).parent;sys.path.insert(0,str(D.parent/'q3-real-v1'))
from raster import camera,row_envelope
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ribbon import geometry,pack,N,M
sys.path.insert(0,__import__('os').environ['ANIMAKER_QA_DIR'])
from strict_crossing_gate import exact
HELD=[(-24,10),(42,-12),(78,17),(132,-18),(170,8),(-102,-15)]
SIZE=300;SC=1800.;CENTER=np.array([0.,-.185,0.])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(P,F):
 q=P[F];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);nn=np.zeros_like(P)
 for i in range(3):np.add.at(nn,F[:,i],n)
 return nn/np.maximum(np.linalg.norm(nn,axis=1)[:,None],1e-15)
def render(P,F,angle):
 m=camera(*angle);q=(P-CENTER)@m.T;uv=q[:,:2]*[SC,-SC]+SIZE/2;z=np.full((SIZE,SIZE),-np.inf);rgb=np.full((SIZE,SIZE,3),[242,240,238],np.uint8);clay=rgb.copy()
 # True smooth geometric normals; material and illumination identical.
 n=norm(P,F);light=np.array([-.45,.65,.85]);light/=np.linalg.norm(light)
 for f in F:
  p=uv[f];lo=np.maximum(np.floor(p.min(0)).astype(int),0);hi=np.minimum(np.ceil(p.max(0)).astype(int),SIZE-1)
  if np.any(lo>hi):continue
  x0,y0=lo;x1,y1=hi;X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);u,v=p[1]-p[0],p[2]-p[0];det=u[0]*v[1]-u[1]*v[0]
  if abs(det)<1e-12:continue
  dx,dy=X-p[0,0],Y-p[0,1];b=(dx*v[1]-dy*v[0])/det;c=(u[0]*dy-u[1]*dx)/det;a=1-b-c;d=a*q[f[0],2]+b*q[f[1],2]+c*q[f[2],2];zz=z[y0:y1+1,x0:x1+1];mask=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(d>zz)
  normal=a[:,:,None]*n[f[0]]+b[:,:,None]*n[f[1]]+c[:,:,None]*n[f[2]];normal/=np.maximum(np.linalg.norm(normal,axis=-1)[:,:,None],1e-15)
  val=.48+.52*np.abs(normal@light);cc=np.clip(val[:,:,None]*[165,146,205],0,255).astype(np.uint8);gray=np.clip(val[:,:,None]*[202,202,202],0,255).astype(np.uint8);zz[mask]=d[mask];rgb[y0:y1+1,x0:x1+1][mask]=cc[mask];clay[y0:y1+1,x0:x1+1][mask]=gray[mask]
 return np.isfinite(z),z,rgb,clay
def topo(P,F):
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
 return dict(V=len(P),T=len(F),components=int(n),Euler=len(P)-len(e)+len(F),unused=len(P)-len(np.unique(F)),boundaryEdges=len(boundary),boundaryComponents=nc,boundaryAllDegree2=all(len(x)==2 for x in bg.values()),boundaryExactlyRoot=set(bg)==set(range(M)),nonManifold=sum(k>2 for k in e.values()),badWinding=sum(k==2 and di[a,b]!=di[b,a] for (a,b),k in e.items()),finite=bool(np.isfinite(P).all()),degenerate=int((area<1e-12).sum()),minArea=float(area.min()),strictCrossingPairs=len(exact(P,F,np.ones(len(F),bool))),tipIncidence=int(np.isin(F,len(P)-1).any(1).sum()))
def sample(P,F):
 rng=np.random.default_rng(421);t=P[F];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;t=t[rng.choice(len(t),10000,p=a/a.sum())];u=np.sqrt(rng.random(10000));v=rng.random(10000)
 return (1-u[:,None])*t[:,0]+(u*(1-v))[:,None]*t[:,1]+(u*v)[:,None]*t[:,2]
def main():
 fz=json.loads((D/'candidate/frozen.json').read_text());final=D/'candidate/final.npz';ctrl=D/'candidate/final-controls.json';assert fz['candidate']==sha(final) and fz['controls']==sha(ctrl)
 a=np.load(final);P,F=a['V'],a['F'];s=np.load(D/'private/distal-source.npz');S,G=s['V'],s['F']
 c=json.loads(ctrl.read_text());x=pack(c['centerX'],c['centerZ'],np.array(c['width']),c['roll'],c['thickness'],c['camber']);Q,J,detail=geometry(x,c['startY'],c['tipY'],details=True);assert np.array_equal(P,Q) and np.array_equal(F,J)
 sourceTopo=topo(S,G);ct=topo(P,F)
 d1=cKDTree(sample(P,F)).query(sample(S,G))[0];d2=cKDTree(sample(S,G)).query(sample(P,F))[0];srms=float(np.sqrt((np.mean(d1*d1)+np.mean(d2*d2))/2))
 frame=dict(maxTurn=float(detail['turn'].max()),p95Turn=float(np.percentile(detail['turn'],95)),maxRollStep=float(np.degrees(np.abs(np.diff(detail['roll']))).max()),minAdjacentWidthDot=float(np.sum(detail['axisW'][:-1]*detail['axisW'][1:],axis=1).min()),maxCurvatureWidth=float(detail['curvatureWidth'].max()),positiveInterior=bool(np.all(detail['width'][:-1]>0)),tailMonotone=bool(np.all(np.diff(detail['width'][np.linspace(0,1,N)>=.85])<=1e-12)),tipWidth=float(detail['width'][-1]),frameFinite=all(np.isfinite(detail[k]).all()for k in detail))
 views=[];imgs=[]
 for ang in HELD:
  sm,sd,sr,sg=render(S,G,ang);m,z,cg,cl=render(P,F,ang);inter=sm&m;gap=row_envelope(sm)&~sm
  views.append(dict(yaw=ang[0],pitch=ang[1],IoU=float(inter.sum()/(sm|m).sum()),gapSourcePixels=int(gap.sum()),gapFalseFill=int((gap&m).sum()),depthMAE=float(np.abs(z[inter]-sd[inter]).mean()),sharedPixels=int(inter.sum())))
  imgs.append([sr,cg,sg,cl])
 hIoU=float(np.mean([v['IoU']for v in views]));depth=float(np.mean([v['depthMAE']for v in views]));gs=sum(v['gapSourcePixels']for v in views);gf=sum(v['gapFalseFill']for v in views)
 gate=dict(heldIoU=hIoU>=.82 and min(v['IoU']for v in views)>=.74,heldDepth=depth<=.0035,surfaceRMS=srms<=.0025,gap=(gf<=.5*gs)if gs>=40 else None,topology=ct['components']==1 and ct['Euler']==1 and ct['boundaryEdges']==M and ct['boundaryComponents']==1 and ct['boundaryAllDegree2']and ct['boundaryExactlyRoot']and ct['finite'] and ct['tipIncidence']==M and not any(ct[k]for k in ['unused','nonManifold','badWinding','degenerate','strictCrossingPairs']),continuity=frame['maxTurn']<=15 and frame['p95Turn']<=10 and frame['maxRollStep']<=18 and frame['minAdjacentWidthDot']>=math.cos(math.radians(45))and frame['maxCurvatureWidth']<=.85 and frame['positiveInterior']and frame['tailMonotone']and frame['tipWidth']==0 and frame['frameFinite'])
 result=dict(scope='one selected actual distal tip; root open; no whole hair',sourceTopology=sourceTopo,candidateTopology=ct,frames=frame,held=views,meanHeldIoU=hIoU,meanDepthMAE=depth,gapSourcePixels=gs,gapFalseFill=gf,surfaceRMS=srms,gate=gate,numericalPass=all(v is True for v in gate.values()),visualGate='pending independent actual review',frozen=fz)
 (D/'evaluation/result.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=1))
 font=ImageFont.truetype('DejaVuSans.ttf',16);board=Image.new('RGB',(6*SIZE,4*SIZE+45),'white');dr=ImageDraw.Draw(board);dr.text((8,4),'Private actual distal strand: source / editable spline ribbon / source clay / candidate clay • same true held camera',fill='black',font=font)
 for i,(ang,rows)in enumerate(zip(HELD,imgs)):
  dr.text((i*SIZE+5,24),f'{ang[0]}° / {ang[1]}°',font=font,fill='black')
  for j,img in enumerate(rows):board.paste(Image.fromarray(img),(i*SIZE,45+j*SIZE))
 board.save(D/'evaluation/actual-held-private.jpg',quality=93)
if __name__=='__main__':main()
