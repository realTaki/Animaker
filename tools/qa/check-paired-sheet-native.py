"""Read-only e21 B observed-control prior replay; no native donor P/I input to constructor."""
from pathlib import Path
import sys,json,hashlib,subprocess,time,collections
import numpy as np
R=Path(__file__).resolve().parents[2]
repo=Path(sys.argv[1]);E=Path(sys.argv[2]);OUT=Path(sys.argv[3]);OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
from tiny_glb import write,SIZE
from strict_crossing_gate import exact
SIZE[2]='VEC2'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
st=time.monotonic();freeze=json.load(open(E/'candidate-freeze.json'));fit=json.load(open(E/'fit-receipt.json'))
obs=E/'observations/observed-controls.json';assert sha(obs)==freeze['observationSHA']==fit['observationsSHA']
for lock in json.load(open(obs))['locks']:
 if not lock['eligible']:continue
 n=lock['name'];ref=E/f'private-candidates/{n}-B.npz'
 assert sha(ref)==freeze['candidates'][f'private-candidates/{n}-B.npz']==fit['arms'][n]['B']['candidatePhysicalSHA']
inp={'locks':[]}
for lock in json.load(open(obs))['locks']:
 if not lock['eligible']:continue
 S=np.asarray(lock['stations'],float);S[:,3:]=np.maximum(S[:,3:],.00025)
 t=(S[:,1]-S[0,1])/(S[-1,1]-S[0,1]);assert np.all(np.diff(t)>0)
 Q=np.column_stack([np.interp(np.linspace(0,1,16),t,S[:,i])for i in range(5)])
 axis=0 if np.median(S[:,3])>=np.median(S[:,4])else 2;minor=2 if axis==0 else 0;sgn=1 if np.median(S[:,minor])>=0 else -1
 inp['locks'].append({'name':lock['name'],'controls':Q.tolist(),'axis':axis,'sign':sgn})
inputf=OUT/'private-controls.json';outputf=OUT/'private-candidates.json';inputf.write_text(json.dumps(inp,allow_nan=False))
subprocess.run(['node',str(R/'tools/qa/paired-sheet-native-run.mjs'),str(inputf),str(outputf)],check=True)
got=json.load(open(outputf))
def topo(P,F):
 adj=collections.defaultdict(list);n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
 for a,b,c in F:
  for i,j in ((a,b),(b,c),(c,a)):adj[tuple(sorted((int(i),int(j))))].append(i<j)
 return {'V':len(P),'T':len(F),'Euler':len(P)-len(adj)+len(F),'zero':int((np.linalg.norm(n,axis=1)<=1e-12).sum()),'open':sum(len(v)==1 for v in adj.values()),'over':sum(len(v)>2 for v in adj.values()),'wrong':int(sum(len(v)==2 and v[0]==v[1]for v in adj.values())),'strictSelf':int(len(exact(P.astype(float),F,np.ones(len(F),bool))))}
def native(P,F,name):
 N=np.zeros(P.shape,float);A=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
 for i in range(3):np.add.at(N,F[:,i],A)
 N=N/np.linalg.norm(N,axis=1,keepdims=True);uv=np.zeros((len(P),2),'<f4')
 p=OUT/(name+'.glb');write(p,[{'name':name,'mesh':0}],[{'name':name,'primitives':[{'attributes':{'POSITION':P,'NORMAL':N.astype('f4'),'TEXCOORD_0':uv},'indices':F.ravel(),'material':0}]}],materials=[{'name':'geometry diagnostic','doubleSided':False}]);m=PosedGLB(p);a=m.parts()[0]
 assert np.array_equal(a.points,P)and np.array_equal(a.triangles,F)
 return {'glbSHA':sha(p),'exactP_I':True}
res=[]
for x in got['locks']:
 n=x['name'];ref=E/f'private-candidates/{n}-B.npz';z=np.load(ref)
 p0=z['P'].astype('f4');f0=z['I'];P=np.array(x['full']['P'],'f4');F=np.array(x['full']['F'],int)
 d=float(np.max(np.abs(P-p0)));fexact=np.array_equal(F,f0)
 assert d<1e-7 and fexact,(n,d,fexact)
 split=np.array(x['splitFront'],'f4');original=p0[:128].reshape(16,8,3)[:,:5]
 split_d=float(np.max(np.abs(split-original)));assert split_d<1e-7
 rp=np.array(x['reduced']['P'],'f4');rf=np.array(x['reduced']['F'],int)
 tf,tr=topo(P,F),topo(rp,rf)
 assert all(q['Euler']==2 and all(q[k]==0 for k in ('zero','open','over','wrong','strictSelf'))for q in (tf,tr)),(n,tf,tr)
 assert x['adaptive']['maxOriginalSampleDeviation']<=.00035+1e-12
 res.append({'name':n,'priorSHA':sha(ref),'priorFloat32PExact':bool(np.array_equal(P,p0)),'maxPositionDeltaM':d,'triangleIndicesExact':bool(fexact),
             'splitActualFrontMaxDeltaM':split_d,'fullTopology':tf,'adaptiveTopology':tr,
             'sharedBoundaryEdit':x['edit'],'adaptiveOriginalRows':16,'adaptiveRetainedRows':len(x['adaptive']['indices']),'adaptiveToleranceM':.00035,'adaptiveActualMaxSampleDeltaM':x['adaptive']['maxOriginalSampleDeviation'],
             'unknownDepthAbstains':x['unknownDepthAbstains'],'nativeFullReadback':native(P,F,n+'-full'),'nativeAdaptiveReadback':native(rp,rf,n+'-adaptive')})
r={'scope':'Engineering parity on exact prior e21 observed-control-derived candidate B, no source geometry read/fit or held scoring; original true 3D/contact/visual negative unchanged. Adaptive sample tolerance not continuous surface or source accuracy. No native arrays included.','observationSHA':sha(obs),'priorFitReceiptSHA':sha(E/'fit-receipt.json'),'priorFreezeSHA':sha(E/'candidate-freeze.json'),'implementationSHA':sha(R/'base/model/paired-sheet.mjs'),'priorEvaluationSHA':sha(E/'evaluation-receipt.json'),'locks':res,'elapsedSeconds':time.monotonic()-st}
(OUT/'result-source-safe.json').write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(r,indent=2),flush=True)
