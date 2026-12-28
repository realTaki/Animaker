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
def roughness(P,F,d):
 nr=normals(P,F)[:-1].reshape(N-1,M,3)
 ang=np.degrees(np.arccos(np.clip((nr[:-1]*nr[1:]).sum(-1),-1,1)))[:-2]
 return dict(maxLongitudinalNormalTurn=float(ang.max()),p95LongitudinalNormalTurn=float(np.percentile(ang,95)),maxHStep=float(np.abs(np.diff(d['sectionH'])).max()),maxCStep=float(np.abs(np.diff(d['sectionC'])).max()),positiveH=bool(np.all(d['sectionH']>0)))
def checkRough(q):return q['maxLongitudinalNormalTurn']<=55 and q['p95LongitudinalNormalTurn']<=25 and q['maxHStep']<=.09 and q['maxCStep']<=.18 and q['positiveH']
def main():
 fz=json.loads((D/'candidate/frozen.json').read_text());arms=fz['arms'];meshes={};result={}
 s=np.load(D/'private/source.npz');S,G=s['V'],s['F'];ss=sample(S,G);meta=json.loads((D/'train/cameras.json').read_text());cams=np.asarray(meta['cameras'])
 cue=np.load(D/'candidate/image-cues.npz') if fz['cueGate']else None
 for arm in arms:
  fn=D/f'candidate/{arm}-final.npz';ctrl=D/f'candidate/{arm}-final-controls.json';assert sha(fn)==fz[arm]['mesh'] and sha(ctrl)==fz[arm]['controls']
  a=np.load(fn);P,F=a['V'],a['F'];meshes[arm]=(P,F);c=json.loads(ctrl.read_text());x=pack(c['centerX'],c['centerZ'],np.array(c['width']),c['roll'],c['thickness'],c['camber'],c['ridge']);Q,J,d=geometry(x,c['startY'],c['tipY'],details=True);assert np.array_equal(P,Q)and np.array_equal(F,J)
  _,_,fine=geometry(x,c['startY'],c['tipY'],np.linspace(0,1,41),True);t=topo(P,F);q,f=frames(d),frames(fine);rough=roughness(P,F,d);cs=sample(P,F);d1=cKDTree(cs).query(ss)[0];d2=cKDTree(ss).query(cs)[0];av=[];cov=[]
  if cue is not None:
   for i,cam in enumerate(cams):
    target=cue[f'n{i}'];seen,n=visible_points(P,F,cam,cue[f'xy{i}']);err=np.degrees(np.arccos(np.clip((n*target).sum(1),-1,1)));err[~seen]=90;av.append(err);cov.append(seen)
  result[arm]=dict(topology=t,actualStations=q,fine41=f,roughness=rough,topoPass=checkTopo(t),continuityPass=checkFrame(q,f),roughnessPass=checkRough(rough),surfaceRMS=float(np.sqrt((np.mean(d1*d1)+np.mean(d2*d2))/2)),observedNormalMAE=float(np.concatenate(av).mean())if av else None,cueCoverage=float(np.concatenate(cov).mean())if cov else None,held=[])
 imageRows={n:[[],[]]for n in ['source']+arms}
 for a in HELD:
  cam=camera(*a);sm,sd,sn=render(S,G,cam);gap=gapmask(sm)
  imageRows['source'][0].append(color(sm,sn,[-.45,.65,.85]));imageRows['source'][1].append(color(sm,sn,[.55,-.35,.85],base=(195,195,195)))
  for arm,(P,F) in meshes.items():
   m,z,n=render(P,F,cam);inter=m&sm;imageRows[arm][0].append(color(m,n,[-.45,.65,.85]));imageRows[arm][1].append(color(m,n,[.55,-.35,.85],base=(195,195,195)))
   result[arm]['held'].append(dict(yaw=a[0],pitch=a[1],IoU=float(inter.sum()/(m|sm).sum()),gapSourcePixels=int(gap.sum()),gapFalseFill=int((gap&m).sum()),depthMAE=float(np.abs(z[inter]-sd[inter]).mean()),sharedPixels=int(inter.sum())))
 for arm,r in result.items():
  r['meanIoU']=float(np.mean([v['IoU']for v in r['held']]));r['minIoU']=min(v['IoU']for v in r['held']);r['meanDepthMAE']=float(np.mean([v['depthMAE']for v in r['held']]));r['gapPixels']=sum(v['gapSourcePixels']for v in r['held']);r['gapFill']=sum(v['gapFalseFill']for v in r['held'])
 a,b=result['A0'],result['R0'];g=dict(depthGain=b['meanDepthMAE']<=.85*a['meanDepthMAE'],rmsGain=b['surfaceRMS']<=.85*a['surfaceRMS'],absoluteShape=b['meanDepthMAE']<=.0035 and b['surfaceRMS']<=.0025,heldIoU=b['meanIoU']>=.82 and b['minIoU']>=.74 and b['meanIoU']>=a['meanIoU']-.01,topology=a['topoPass']and b['topoPass'],continuity=a['continuityPass']and b['continuityPass'],roughness=a['roughnessPass']and b['roughnessPass'],gap=b['gapFill']<=a['gapFill'] if a['gapPixels']>=40 else None)
 interaction=None
 if 'A1'in arms:
  aa,rr=result['A1'],result['R1'];interaction={k:(rr[k]-b[k])-(aa[k]-a[k])for k in ['meanDepthMAE','surfaceRMS','meanIoU']}
  interaction['R1vsR0_practicalNumeric']=bool(rr['meanDepthMAE']<=.85*b['meanDepthMAE']and rr['surfaceRMS']<=.85*b['surfaceRMS']and rr['meanIoU']>=b['meanIoU']-.01 and rr['topoPass']and rr['continuityPass']and rr['roughnessPass'])
 out=dict(scope='separate actual third-longest strand, primary masks-only richer family; secondary known-light interaction',sourceTopology=topo(S,G),results=result,primaryGate=g,primaryNumericPass=all(v is True for k,v in g.items()if k!='gap')and g['gap']is not False,secondaryInteraction=interaction,visualGate='pending independent review',frozen=fz)
 (D/'evaluation/result.json').write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=1))
 def board(names,filename):
  font=ImageFont.truetype('DejaVuSans.ttf',16);L=130;H=50;img=Image.new('RGB',(L+6*SIZE,2*len(names)*SIZE+H),'white');dr=ImageDraw.Draw(img)
  dr.text((6,3),'Actual held source/independent ribbon candidates | fixed front and counter-light | actual geometry, same camera',font=font,fill='black')
  for i,ang in enumerate(HELD):
   dr.text((L+i*SIZE+5,25),f'{ang[0]}° / {ang[1]}°',font=font,fill='black')
   for k in range(2):
    for j,n in enumerate(names):
     y=H+(k*len(names)+j)*SIZE;img.paste(Image.fromarray(imageRows[n][k][i]),(L+i*SIZE,y))
  for k in range(2):
   for j,n in enumerate(names):dr.text((5,H+(k*len(names)+j)*SIZE+SIZE//2),n+(' counter'if k else ''),font=font,fill='black')
  img.save(D/f'evaluation/{filename}',quality=92)
 board(['source','A0','R0'],'actual-primary-private.jpg')
 if 'A1'in arms:board(['source','A0','R0','A1','R1'],'actual-secondary-private.jpg')
if __name__=='__main__':main()
