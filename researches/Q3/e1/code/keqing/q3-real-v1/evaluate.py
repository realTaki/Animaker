"""Separate source-truth evaluation. Requires frozen candidates."""
import numpy as np,json,sys,hashlib,time
from pathlib import Path
from collections import Counter,defaultdict
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image,ImageDraw,ImageFont
from raster import private_local,render,row_envelope,HELD,H
D=Path(__file__).parent
# Use existing independently vetted geometry gate only.
sys.path.insert(0,__import__('os').environ['ANIMAKER_QA_DIR'])
from strict_crossing_gate import exact
def receipt(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def topology(P,F):
 e=Counter(tuple(sorted([int(a),int(b)]))for f in F for a,b in zip(f,np.roll(f,-1)))
 direct=Counter((int(a),int(b))for f in F for a,b in zip(f,np.roll(f,-1)))
 edges=np.array(list(e));adj=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(P),len(P))).tocsr();n,l=connected_components(adj,directed=False)
 area=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)/2
 crosses=exact(P,F,np.ones(len(F),bool))
 return dict(V=len(P),T=len(F),components=int(n),unused=len(P)-len(np.unique(F)),boundary=sum(k==1 for k in e.values()),edgeIncidenceNot2=sum(k!=2 for k in e.values()),windingDisagreement=sum(direct[a,b]!=direct[b,a]for a,b in e),Euler=len(P)-len(e)+len(F),areaMin=float(area.min()),degenerate=int((area<1e-12).sum()),finite=bool(np.isfinite(P).all()),strictCrossingPairs=len(crosses))
def sample(P,F,n=10000):
 rng=np.random.default_rng(421);t=P[F];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
 tri=t[rng.choice(len(t),n,p=a/a.sum())];u=rng.random(n);v=rng.random(n);r=np.sqrt(u)
 return (1-r[:,None])*tri[:,0]+(r*(1-v))[:,None]*tri[:,1]+(r*v)[:,None]*tri[:,2]
def sections(P,F,levels):
 res=[]
 for h in levels:
  # robust connected segments, no single vertex exactly on plane in typical real model. Use same tolerance.
  ed=[]
  for f in F:
   t=P[f];p=[]
   for a,b in zip(t,np.roll(t,-1,axis=0)):
    if (a[1]<h and b[1]>=h)or(b[1]<h and a[1]>=h):
     k=(h-a[1])/(b[1]-a[1]);p.append(tuple(np.round((a+k*(b-a))[[0,2]],8)))
   if len(p)==2 and p[0]!=p[1]:ed.append(p)
  g=defaultdict(set)
  for a,b in ed:g[a].add(b);g[b].add(a)
  seen=set();count=0;closed=0
  for a in g:
   if a in seen:continue
   q=[a];seen.add(a);part=[]
   while q:
    x=q.pop();part.append(x)
    for w in g[x]:
     if w not in seen:q.append(w);seen.add(w)
   count+=1;closed+=int(all(len(g[x])==2 for x in part))
  res.append([count,closed])
 return np.array(res)
def main():
 source=Path(sys.argv[1]);out=D/'evaluation';cand=D/'candidates'
 frozen=json.loads((cand/'frozen.json').read_text())
 for a in ['A','B']:
  p=cand/f'{a}-final.npz';assert frozen[a]==receipt(p)
 S=private_local(source);meshes={n:(np.load(cand/f'{n}-final.npz')['V'],np.load(cand/f'{n}-final.npz')['F'])for n in 'AB'}
 results={};Ssample=sample(*S);levels=np.linspace(.856,1.336,100)-1.095
 src_sections=sections(*S,levels);source_stats=dict(sectionCountHistogram=dict(Counter(map(int,src_sections[:,0]))),allClosed=bool((src_sections[:,0]==src_sections[:,1]).all()))
 for n,(P,F) in meshes.items():
  topo=topology(P,F);cs=sample(P,F);d1=cKDTree(cs).query(Ssample)[0];d2=cKDTree(Ssample).query(cs)[0];sec=sections(P,F,levels)
  results[n]=dict(topology=topo,surfaceRMS=float(np.sqrt((np.mean(d1*d1)+np.mean(d2*d2))/2)),sourceToCandidateRMS=float(np.sqrt(np.mean(d1*d1))),candidateToSourceRMS=float(np.sqrt(np.mean(d2*d2))),sectionCountHistogram=dict(Counter(map(int,sec[:,0]))),sectionMAE=float(np.abs(sec[:,0]-src_sections[:,0]).mean()),allSectionsClosed=bool((sec[:,0]==sec[:,1]).all()),views=[])
 board=Image.new('RGB',(4*384,2*(3*384+35)+35),'white');d=ImageDraw.Draw(board);font=ImageFont.truetype('DejaVuSans.ttf',15)
 d.text((8,6),'Private real Keqing tail: actual source / envelope A / multi-run B (same camera and 1200T budget)',fill='black',font=font)
 for i,(yaw,pitch) in enumerate(HELD):
  sm,sd,srgb=render(*S,yaw,pitch);gap=row_envelope(sm)&~sm;images=[srgb]
  for n,(P,F) in meshes.items():
   mask,depth,rgb=render(P,F,yaw,pitch);images.append(rgb);inter=mask&sm;uni=mask|sm;count=int(inter.sum());v=dict(yaw=yaw,pitch=pitch,IoU=float(count/uni.sum()),sourceGapPixels=int(gap.sum()),falseGapFill=int((gap&mask).sum()),sharedPixels=count,depthMAE=float(np.abs(depth[inter]-sd[inter]).mean()) if count else None)
   results[n]['views'].append(v)
  col=i%4;row=i//4;x=col*384;y=35+row*(3*384+35);d.text((x+5,y+4),f'Held {yaw}°/{pitch}° | source/A/B',font=font,fill='black')
  for j,img in enumerate(images):board.paste(Image.fromarray(img),(x,y+29+j*384))
 for n,r in results.items():
  r['meanHeldIoU']=float(np.mean([v['IoU']for v in r['views']]));r['sumFalseGapFill']=sum(v['falseGapFill']for v in r['views']);r['sumSourceGapPixels']=sum(v['sourceGapPixels']for v in r['views']);r['meanDepthMAE']=float(np.mean([v['depthMAE']for v in r['views']if v['depthMAE']is not None]));r['depthMAEnormalizedH']=r['meanDepthMAE']/H
 a,b=results['A'],results['B'];t1,t2=[r['topology']for r in (a,b)]
 def valid(t):return t['finite']and t['components']==1 and not any(t[k]for k in ['unused','edgeIncidenceNot2','windingDisagreement','degenerate','strictCrossingPairs'])and 1176<=t['T']<=1200
 gate=dict(heldIoU=b['meanHeldIoU']-a['meanHeldIoU']>=.02,gapReduction=b['sumFalseGapFill']<=.75*a['sumFalseGapFill'] if a['sumFalseGapFill'] else False,surfaceRMS=b['surfaceRMS']<=1.05*a['surfaceRMS'],comparableMesh=valid(t1)and valid(t2)and abs(t1['T']-t2['T'])/max(t1['T'],t2['T'])<=.02 and all(json.loads((cand/f'{n}-raw.json').read_text())['boundaryPositive']==0 for n in 'AB'))
 result=dict(scope='actual real isolated tail; approximate closed hull, no production role',source=source_stats,results=results,gate=gate,support=all(gate.values()),candidateSHA=frozen)
 (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));board.save(out/'actual-held-source-ab-private.jpg',quality=91)
 print(json.dumps({n:{k:v for k,v in r.items()if k not in ['views']}for n,r in results.items()},indent=1));print(gate)
if __name__=='__main__':main()
