import sys,json,hashlib,ast,time,collections
from pathlib import Path
import os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.stats import qmc
from scipy.ndimage import binary_erosion,distance_transform_edt
sys.path.insert(0,str(Path(os.environ['ANIMAKE_HEAD_OPT_HELPERS']).resolve(strict=True)));sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO']).resolve(strict=True)/'base/qa'))
from opt_head import load,components
from render_views import Camera,raster,clay,visible_edges
from strict_crossing_gate import exact,cross_exact,mesh
from tiny_glb import write
D=Path(__file__).parent;W=D.parent;f=json.loads((D/'candidate-freeze.json').read_text());old=json.loads((W/'candidate-freeze.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for k,v in f['candidateSha'].items():assert sha(D/k)==v
for k,v in old['candidateSha'].items():assert sha(W/k)==v
assert sha(W/'candidate-freeze.json')==f['oldFreezeSha']
arms={'A':np.load(W/'candidate-A.npz'),'B':np.load(W/'candidate-B.npz'),'High':np.load(W/'candidate-B-dense-intermediate.npz'),'C':np.load(D/'candidate-C.npz')};assert np.array_equal(arms['A']['I'],arms['B']['I'])
g=load('Sick')['g'];P0,T0=g['P'],g['T'];cs=components(P0,g['F']);fi=np.repeat(np.arange(len(g['F'])),[len(x)-2 for x in g['F']]);ear=np.isin(fi,cs[7]['rawFaceIndices']);idx=np.unique(T0[ear]);V=P0[idx];F=np.searchsorted(idx,T0[ear]);q=np.load(W/'private-source-patch-roster.npz');pi=q['triangleIDs'];ring=q['boundary'];assert len(pi)==370 and len(ring)==96
pF=F[pi];outside=np.delete(F,pi,axis=0);keep=np.unique(outside);assert set(ring)<=set(keep);hostidx=np.unique(T0[~ear]);H,HT=P0[hostidx],np.searchsorted(hostidx,T0[~ear])
assert all(np.array_equal(q['P'][:96],V[ring])for q in arms.values())
q=ast.parse(Path(os.environ['ANIMAKE_EAR_EVAL_SOURCE']).resolve(strict=True).read_text());need={'closest','areas','sample','stats','geometry','area_norm'};fn=[x for x in q.body if isinstance(x,ast.FunctionDef)and x.name in need];from collections import Counter;exec(compile(ast.Module(body=fn,type_ignores=[]),'helpers','exec'))
def cam(y,p=0):return Camera([.0684,1.149,.026],.048,y,p,(360,360))
def capture(P,I,y,p=0):
 c=cam(y,p);Q=c(P);h,b,d=raster(Q,I,c.size,one_sided=False);m=h>=0;n=np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30);nc=n@c.axes.T;norm=np.zeros((*m.shape,3));norm[m]=nc[h[m]];return {'hit':h,'mask':m,'depth':d,'normal':norm,'clay':clay(P,I,h,c),'wire':visible_edges(Q,I,d,c.span*.0012)}
def metric(a,b):
 ea=a&~binary_erosion(a);eb=b&~binary_erosion(b);d=float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())/2)if ea.any()and eb.any()else None;return {'iou':float((a&b).sum()/max((a|b).sum(),1)),'boundaryPx':d}
def dat(a,b):
 m=a['mask']&b['mask'];d=abs(a['depth'][m]-b['depth'][m])*1000;deg=np.degrees(np.arccos(np.clip((a['normal'][m]*b['normal'][m]).sum(1),-1,1)))
 return {**metric(a['mask'],b['mask']),'commonPx':int(m.sum()),'depthMeanMm':float(d.mean()),'depthP95Mm':float(np.quantile(d,.95)),'normalMeanDeg':float(deg.mean()),'normalP95Deg':float(np.quantile(deg,.95))}
def assemble(P,I):
 n=len(keep);bd=np.searchsorted(keep,ring);mapidx=np.r_[bd,np.arange(n,n+len(P)-len(ring))];FF=np.vstack([np.searchsorted(keep,outside),mapidx[I]]);U=np.vstack([V[keep],P[96:]])
 assert np.array_equal(U[FF[:len(outside)]],V[outside])
 return U,FF
def boundary_map(F):
 out=collections.defaultdict(list)
 for j,t in enumerate(F):
  for a,b in zip(t,np.roll(t,-1)):out[tuple(sorted((int(a),int(b))))].append(j)
 return out
outsideEdge=boundary_map(outside);sourceEdge=boundary_map(pF)
def normals(P,I):
 T=P[I];n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
outN=normals(V,outside);srcN=normals(V,pF)
boundPairs=[(int(a),int(b))for a,b in zip(ring,np.roll(ring,-1))]
# Source true native across actual same prior outer boundary. candidate seam compares actual face normals, not matched stored N.
def source_seam():
 ds=[]
 for a,b in boundPairs:
  k=tuple(sorted((a,b)));assert len(outsideEdge[k])==len(sourceEdge[k])==1
  ds.append(np.degrees(np.arccos(np.clip(outN[outsideEdge[k][0]]@srcN[sourceEdge[k][0]],-1,1))))
 return {'medianDeg':float(np.median(ds)),'p95Deg':float(np.quantile(ds,.95)),'maxDeg':float(max(ds))}
def seam(P,I):
 E=boundary_map(I);N=normals(P,I);ds=[]
 for j,(a,b) in enumerate(boundPairs):
  k=tuple(sorted((a,b)));q=tuple(sorted((j,(j+1)%96)));assert len(E[q])==len(outsideEdge[k])==1
  ds.append(np.degrees(np.arccos(np.clip(outN[outsideEdge[k][0]]@N[E[q][0]],-1,1))))
 return {'medianDeg':float(np.median(ds)),'p95Deg':float(np.quantile(ds,.95)),'maxDeg':float(max(ds))}
st=time.monotonic();sourceSample=sample(V,pF,8192);states={};full={}
srcHost=len(cross_exact(V,pF,H,HT));sourceFullSelf=len(exact(V.astype(float),F,np.ones(len(F),bool)));sourceSeam=source_seam()
for k,a in arms.items():
 P,I=a['P'],a['I'];q=sample(P,I,8192);s0=stats(closest(sourceSample,P,I)[2]);s1=stats(closest(q,V,pF)[2]);U,FU=assemble(P,I);full[k]=(U,FU)
 # actual whole ear outside native 30-edge root, patch exact source interface, retained outer native host.
 G=geometry(U,FU);Gpatch=geometry(P,I);nHost=len(cross_exact(P,I,H,HT));states[k]={'trueSourceToCandidate':s0,'candidateToTrueSource':s1,'meanDirectionalP95Mm':(s0['p95Mm']+s1['p95Mm'])/2,'meanDirectionalMeanMm':(s0['meanMm']+s1['meanMm'])/2,'fullEarGeometry':G,'patchGeometry':Gpatch,'actualSeam':seam(P,I),'patchVsNativeHostStrict':nHost}
 print(k,states[k]['meanDirectionalP95Mm'],G['selfStrict'],states[k]['actualSeam'],nHost,flush=True)
# Held new source actual patch render (known source identity, exact physical normals) only after freeze.
held=[(50,0),(70,0),(100,0),(130,0),(80,-15),(80,15),(110,-15),(110,15)];train=[(60,0),(90,0),(120,0)];rows=[];out=D/'held';out.mkdir(exist_ok=True)
for y,p in held+train:
 name=f'y{y:03d}_e{p:+03d}';a=capture(V,pF,y,p)
 if(y,p)in held:
  Image.fromarray(a['clay']).save(out/f'{name}-source-clay.png');Image.fromarray(a['mask'].astype('uint8')*255).save(out/f'{name}-source-mask.png')
  n=np.full(a['clay'].shape,248,np.uint8);n[a['mask']]=np.round((a['normal'][a['mask']]+1)*127.5).astype('uint8');Image.fromarray(n).save(out/f'{name}-source-normal.png')
 row={'view':name,'held':(y,p)in held,'sourceFilesSha':{k:sha(out/f'{name}-source-{k}.png')for k in ['clay','mask','normal']}if(y,p)in held else None}
 for k,q in arms.items():row[k]=dat(a,capture(q['P'],q['I'],y,p))
 rows.append(row)
# Actual standard ear-only merged native patch diagnostic. No rig or bake and no source raw exported outside private.
glbs={}
for k,(P,I) in full.items():
 name=D/f'ear-{k}-diagnostic.glb' if k=='C' else W/f'ear-{k}-diagnostic.glb'
 if k=='C':write(name,[{'name':'NativeEarOutside_RebuiltPatch','mesh':0}],[{'name':'NativeEarOutside_RebuiltPatch','primitives':[{'attributes':{'POSITION':P,'NORMAL':area_norm(P,I)},'indices':I.reshape(-1),'material':0}]}],materials=[{'name':'geometry only clay','doubleSided':True}]);
 _,v,t,_=mesh(name,'NativeEarOutside_RebuiltPatch',0);assert np.array_equal(v,P.astype('f4').astype(float))and np.array_equal(t,I);glbs[k]=sha(name)
# Actual board full native ear with unchanged outside and real patch shape source/A/high/B.
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';Fnt=ImageFont.truetype(font,20);sm=ImageFont.truetype(font,13);S=250;angles=[(50,0),(90,0),(100,0),(130,0),(80,15)]
board=Image.new('RGB',(S*5,(S+24)*5+64),'#eeeae2');dr=ImageDraw.Draw(board)
dr.text((9,4),'Sick native concha / antihelix | feature-aware retopology from actual high detail',font=Fnt,fill='#25435a')
dr.text((9,31),'Actual source complete native ear & exact boundary/outside; A/B/C final198T patch, high independent2252T. Fixed cameras.',font=sm,fill='#25435a')
for i,(y,p)in enumerate(angles):
 for j,(nm,X,T)in enumerate([('Native actual',V,F),('A direct low',*full['A']),('B independent high',*full['High']),('B after retopo',*full['B']),('C feature retopo',*full['C'])]):
  r=capture(X,T,y,p);yy=64+j*(S+24);board.paste(Image.fromarray(r['clay']).resize((S,S)),(i*S,yy));dr.text((i*S+6,yy+S+3),nm,font=sm,fill='#25435a')
 dr.text((i*S+5,48),f'{y}° / elev{p}',font=sm,fill='#25435a')
board.save(D/'actual-feature-retopo-comparison.jpg',quality=92)
# Actual local patch clay and visible wire below; same physically coherent interface.
S=260;board=Image.new('RGB',(S*5,(S+22)*3+65),'#eeeae2');dr=ImageDraw.Draw(board)
dr.text((9,4),'Actual selected 370T source patch | final triangle budget matched',font=Fnt,fill='#25435a');dr.text((9,30),'Side source and models; contour seam geometry retained, source original inner triangles withheld at fit.',font=sm,fill='#25435a')
for i,(k,p,t) in enumerate([('Native source',V,pF),('A direct low',arms['A']['P'],arms['A']['I']),('B dense sculpt',arms['High']['P'],arms['High']['I']),('B retopo',arms['B']['P'],arms['B']['I']),('C feature',arms['C']['P'],arms['C']['I'])]):
 a=capture(p,t,90,0);b=capture(p,t,100,0);im=a['clay'].copy();im[a['wire']]=[67,85,102]
 for j,x in enumerate([a['clay'],im,b['clay']]):
  yy=65+j*(S+22);board.paste(Image.fromarray(x).resize((S,S)),(i*S,yy));dr.text((i*S+6,yy+S+3),[k+' side clay',k+' actual wire',k+' held100°'][j],font=sm,fill='#25435a')
board.save(D/'actual-feature-patch-clay-wire.jpg',quality=92)
rowsH=[z for z in rows if z['held']];avg=lambda k,m:float(np.mean([q[k][m]for q in rowsH if q[k][m]is not None]));front=next(z for z in rows if z['view']=='y090_e+00')
agg={k:{'trueP95Mm':states[k]['meanDirectionalP95Mm'],'trueMeanMm':states[k]['meanDirectionalMeanMm'],'trainingGraphDepthMeanMm':front[k]['depthMeanMm'],'trainingGraphDepthP95Mm':front[k]['depthP95Mm'],'heldContourMeanPx':avg(k,'boundaryPx'),'heldIoUMean':avg(k,'iou'),'heldDepthMeanMm':avg(k,'depthMeanMm'),'heldNormalMeanDeg':avg(k,'normalMeanDeg'),'seamP95Deg':states[k]['actualSeam']['p95Deg'],'fullStrictSelf':states[k]['fullEarGeometry']['selfStrict'],'patchHostCross':states[k]['patchVsNativeHostStrict']}for k in arms}
a=agg['A'];b=agg['B'];c=agg['C'];GG=states['C']['fullEarGeometry']
res={'elapsedEvalSec':time.monotonic()-st,'sourceNative':{'fullEarSelf':sourceFullSelf,'patchHostStrict':srcHost,'actualSeam':sourceSeam,'earBoundaryEdges':30},'aggregate':agg,'states':states,'views':rows,'actualSourceBoundary96Exact':True,'entireOutsideEarTrianglesExact':True,'finalLowTopologyMatched198ButFeatureChanged':all(len(arms[k]['I'])==198 for k in ['A','B','C']) and not np.array_equal(arms['B']['I'],arms['C']['I']),'actualGLBSha':glbs,'boardSha':{p:sha(D/p)for p in ['actual-feature-retopo-comparison.jpg','actual-feature-patch-clay-wire.jpg']},'gates':{'trueP9510pctVsBAndNoWorseA':1-c['trueP95Mm']/b['trueP95Mm']>=.10 and c['trueP95Mm']<=a['trueP95Mm'],'heldContourNonworse':c['heldContourMeanPx']<=b['heldContourMeanPx']+.25,'graphDepth10pctVsB':1-c['trainingGraphDepthMeanMm']/b['trainingGraphDepthMeanMm']>=.10,'heldDepthNonworse':c['heldDepthMeanMm']<=b['heldDepthMeanMm'],'heldNormalNonworse':c['heldNormalMeanDeg']<=b['heldNormalMeanDeg'],'seamNonworse':c['seamP95Deg']<=b['seamP95Deg'],'physical':GG['selfStrict']==0 and GG['boundary']==30 and GG['nonmanifold']==0 and GG['sameDirected']==0 and GG['degenerate']==0 and c['patchHostCross']==0}}
(D/'evaluation-receipt.json').write_text(json.dumps(res,indent=2,default=lambda x:x.item())+'\n')
print(agg,res['gates'],flush=True)
