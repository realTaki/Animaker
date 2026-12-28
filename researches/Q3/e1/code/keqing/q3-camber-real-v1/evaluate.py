from pathlib import Path
import numpy as np,json,hashlib,sys,math
from PIL import Image,ImageDraw,ImageFont
from collections import Counter,defaultdict
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from photometry import camera,render,color,visible_points,normals,HELD,SIZE,SC
from ribbon import geometry,pack,N,M
D=Path(__file__).parent;sys.path.insert(0,__import__('os').environ['ANIMAKER_QA_DIR'])
from strict_crossing_gate import exact
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gapmask(m):
 a=np.zeros_like(m,bool)
 for i,v in enumerate(m):
  q=np.flatnonzero(v)
  if len(q):a[i,q[0]:q[-1]+1]=True
 return a&~m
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
def frames(d):
 return dict(maxTurn=float(d['turn'].max()),p95Turn=float(np.percentile(d['turn'],95)),maxRollStep=float(np.degrees(np.abs(np.diff(d['roll']))).max()),minAdjacentWidthDot=float(np.sum(d['axisW'][:-1]*d['axisW'][1:],axis=1).min()),maxCurvatureWidth=float(d['curvatureWidth'].max()),positiveInterior=bool(np.all(d['width'][:-1]>0)),tailMonotone=bool(np.all(np.diff(d['width'][np.linspace(0,1,len(d['width']))>=.85])<=1e-12)),tipWidth=float(d['width'][-1]),frameFinite=all(np.isfinite(d[k]).all()for k in d))
def checkTopo(t):
 return t['components']==1 and t['Euler']==1 and t['boundaryEdges']==M and t['boundaryComponents']==1 and t['boundaryAllDegree2'] and t['boundaryExactlyRoot'] and t['finite'] and t['tipIncidence']==M and t['T']==312 and not any(t[k]for k in ['unused','nonManifold','badWinding','degenerate','strictCrossingPairs'])
def checkFrame(q,f):
 return q['maxTurn']<=25 and q['maxRollStep']<=30 and q['minAdjacentWidthDot']>=math.cos(math.radians(55)) and f['maxTurn']<=15 and f['p95Turn']<=10 and f['maxRollStep']<=18 and f['minAdjacentWidthDot']>=math.cos(math.radians(45)) and f['maxCurvatureWidth']<=.85 and f['positiveInterior'] and f['tailMonotone'] and f['tipWidth']==0 and f['frameFinite']
def main():
 fz=json.loads((D/'candidate/frozen.json').read_text());meshes={};result={}
 s=np.load(D/'private/source.npz');S,G=s['V'],s['F'];ss=sample(S,G)
 cue=np.load(D/'candidate/image-cues.npz');meta=json.loads((D/'train/cameras.json').read_text());cams=np.asarray(meta['cameras'])
 for arm in 'AB':
  fn=D/f'candidate/{arm}-final.npz';ctrl=D/f'candidate/{arm}-final-controls.json';assert sha(fn)==fz[arm]['mesh'] and sha(ctrl)==fz[arm]['controls']
  a=np.load(fn);P,F=a['V'],a['F'];meshes[arm]=(P,F);c=json.loads(ctrl.read_text());x=pack(c['centerX'],c['centerZ'],np.array(c['width']),c['roll'],c['thickness'],c['camber']);Q,J,d=geometry(x,c['startY'],c['tipY'],details=True);assert np.array_equal(P,Q)and np.array_equal(F,J)
  _,_,fine=geometry(x,c['startY'],c['tipY'],np.linspace(0,1,41),True)
  t=topo(P,F);q,f=frames(d),frames(fine);cs=sample(P,F);d1=cKDTree(cs).query(ss)[0];d2=cKDTree(ss).query(cs)[0]
  av=[];cov=[]
  for i,cam in enumerate(cams):
   target=cue[f'n{i}'];seen,n=visible_points(P,F,cam,cue[f'xy{i}']);err=np.degrees(np.arccos(np.clip((n*target).sum(1),-1,1)));err[~seen]=90;av.append(err);cov.append(seen)
  result[arm]=dict(topology=t,actualStations=q,fine41=f,topoPass=checkTopo(t),continuityPass=checkFrame(q,f),surfaceRMS=float(np.sqrt((np.mean(d1*d1)+np.mean(d2*d2))/2)),observedNormalMAE=float(np.concatenate(av).mean()),cueCoverage=float(np.concatenate(cov).mean()),held=[])
 rows=[[],[],[],[],[],[]]
 for a in HELD:
  cam=camera(*a);sm,sd,sn=render(S,G,cam);gap=gapmask(sm);items=[(sm,sn)]
  for arm,(P,F) in meshes.items():
   m,z,n=render(P,F,cam);inter=m&sm;items.append((m,n));result[arm]['held'].append(dict(yaw=a[0],pitch=a[1],IoU=float(inter.sum()/(m|sm).sum()),gapSourcePixels=int(gap.sum()),gapFalseFill=int((gap&m).sum()),depthMAE=float(np.abs(z[inter]-sd[inter]).mean()),sharedPixels=int(inter.sum())))
  for j,(m,n) in enumerate(items):
   rows[j].append(color(m,n,[-.45,.65,.85]));rows[j+3].append(color(m,n,[.55,-.35,.85],base=(195,195,195)))
 for arm,r in result.items():
  r['meanIoU']=float(np.mean([v['IoU']for v in r['held']]));r['minIoU']=min(v['IoU']for v in r['held']);r['meanDepthMAE']=float(np.mean([v['depthMAE']for v in r['held']]));r['gapPixels']=sum(v['gapSourcePixels']for v in r['held']);r['gapFill']=sum(v['gapFalseFill']for v in r['held'])
 a,b=result['A'],result['B'];g=dict(depthGain=b['meanDepthMAE']<=.85*a['meanDepthMAE'],rmsGain=b['surfaceRMS']<=.85*a['surfaceRMS'],absoluteShape=b['meanDepthMAE']<=.0035 and b['surfaceRMS']<=.0025,heldIoU=b['meanIoU']>=.82 and b['minIoU']>=.74 and b['meanIoU']>=a['meanIoU']-.015,topology=a['topoPass']and b['topoPass'],continuity=a['continuityPass']and b['continuityPass'],normalCue=b['cueCoverage']>=.9 and b['observedNormalMAE']<=.85*a['observedNormalMAE'],gap=b['gapFill']<=a['gapFill'] if a['gapPixels']>=40 else None)
 out=dict(scope='one separate actual real source strand; controlled known-light only',sourceTopology=topo(S,G),results=result,gate=g,numericalPass=all(v is True for k,v in g.items()if k!='gap')and g['gap']is not False,visualGate='pending independent review',frozen=fz)
 (D/'evaluation/result.json').write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=1))
 board=Image.new('RGB',(6*SIZE,6*SIZE+43),'white');dr=ImageDraw.Draw(board);font=ImageFont.truetype('DejaVuSans.ttf',16)
 dr.text((6,3),'Actual source / A masks / B masks+image normals | front and counter-light from same six held true cameras',font=font,fill='black')
 for i,ang in enumerate(HELD):
  dr.text((i*SIZE+5,23),f'{ang[0]}° / {ang[1]}°',font=font,fill='black')
  for j in range(6):board.paste(Image.fromarray(rows[j][i]),(i*SIZE,43+j*SIZE))
 board.save(D/'evaluation/actual-held-private.jpg',quality=93)
if __name__=='__main__':main()
