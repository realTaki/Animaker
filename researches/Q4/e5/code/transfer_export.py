"""Same source barycentric attribute transfer for both actual candidate topologies."""
import argparse,json,time
from pathlib import Path
import numpy as np
from glb_io import *
def unit(n):return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20)
def transfer(A,T,F,R):
 tri=F[R['sourceTriangle']];w=R['bary'];ix=R['sourceExactVertex'];exact=ix>=0
 def sample(v,normalize=False):
  z=np.einsum('ij,ijk->ik',w,v[tri].astype(float))
  if normalize:z=unit(z)
  z=z.astype(v.dtype);z[exact]=v[ix[exact]];return z
 cand={k:sample(v,k=='NORMAL') for k,v in A.items() if k not in ('POSITION','JOINTS_0','WEIGHTS_0')}
 cand['POSITION']=R['P']
 joint=np.zeros((len(tri),4),A['JOINTS_0'].dtype);weight=np.zeros((len(tri),4),A['WEIGHTS_0'].dtype)
 for i,(ids,ww) in enumerate(zip(tri,w)):
  if exact[i]:joint[i]=A['JOINTS_0'][ix[i]];weight[i]=A['WEIGHTS_0'][ix[i]];continue
  d={}
  for j,coef in zip(ids,ww):
   for z,a in zip(A['JOINTS_0'][j],A['WEIGHTS_0'][j]):
    if a>0:d[int(z)]=d.get(int(z),0.)+float(coef*a)
  q=sorted(d.items(),key=lambda x:(-x[1],x[0]))[:4];tot=sum(v for _,v in q);assert tot>0
  for col,(k,v) in enumerate(q):joint[i,col]=k;weight[i,col]=v/tot
 cand['JOINTS_0']=joint;cand['WEIGHTS_0']=weight
 D={'POSITION':sample(T['POSITION'])}
 N0=A['NORMAL'].astype(float);N1=N0+T['NORMAL'].astype(float)
 q=unit(np.einsum('ij,ijk->ik',w,N1[tri]));dd=(q-cand['NORMAL'].astype(float)).astype(np.float32);dd[exact]=T['NORMAL'][ix[exact]];D['NORMAL']=dd
 return cand,D
def check(src,dest,attrs,F,D,arm,c):
 j0,b0=read(src);j1,b1=read(dest);n0,p0,A0,F0,T0=head(j0,b0);n1,p1,A1,F1,T1=head(j1,b1)
 assert n0==n1 and b1[:len(b0)]==b0
 # original primitive references are append-only: all other original accessors, views, images, materials, nodes and animation exact.
 for k in ['nodes','animations','skins','materials','textures','images','samplers','scenes','scene']:
  assert j0.get(k)==j1.get(k),(k,arm)
 assert j0['accessors']==j1['accessors'][:len(j0['accessors'])] and j0['bufferViews']==j1['bufferViews'][:len(j0['bufferViews'])]
 for i,m in enumerate(j0['meshes']):
  if i!=n0['mesh']:assert m==j1['meshes'][i]
 assert p0['material']==p1['material']
 assert np.array_equal(F,F1)
 assert all(np.array_equal(v,A1[k]) for k,v in attrs.items()) and all(np.array_equal(v,T1[k]) for k,v in D.items())
 return dict(sha256=sha(dest),bytes=Path(dest).stat().st_size,actualV=len(F1) and len(A1['POSITION']),actualT=len(F1),baseBinaryPrefixExact=True,allOtherNativeSceneExact=True,actualAttributesExact=True,actualMorphExact=True,actualP_sha=hasharr(A1['POSITION']),actualI_sha=hasharr(F1),actualMorphPosition_sha=hasharr(T1['POSITION']),actualWeightSumError=float(np.abs(A1['WEIGHTS_0'].sum(1)-1).max()),actualNormalsUnitMaxError=float(np.abs(np.linalg.norm(A1['NORMAL'],axis=1)-1).max()),actualAllWeightsAndJointsSameSourceRigid=bool(np.array_equal(np.unique(A1['JOINTS_0'],axis=0),np.unique(A0['JOINTS_0'],axis=0)) and np.array_equal(np.unique(A1['WEIGHTS_0'],axis=0),np.unique(A0['WEIGHTS_0'],axis=0))))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--cage',type=Path,required=True);a=ap.parse_args();assert sha(a.source)==EXPECTED and sha(a.cage)==PROTOCOL['cage_sha256']
 j,b=read(a.source);n,p,A,F,T=head(j,b);c=json.load(open(a.cage));out=ROOT/'candidate';out.mkdir(exist_ok=False);result={}
 for arm in 'AB':
  r=np.load(ROOT/'reduced'/f'{arm}-private.npz');attrs,D=transfer(A,T,F,r)
  I=r['I'];extras={'retopologyStudy':{'arm':arm,'source':'R194 native same source','attributeTransfer':'same nearest triangle barycentric'},'units':'metres'}
  if arm=='B':extras.update(restControlCount=2240,controlQuadCount=2238,controlLandmarkLoops=c['loops'],realMeshEdgeLoops=c['loops'],semanticLoops=c['loops'],positionSampling='original high-level lineage IDs, not raw low cage')
  target=out/f'{arm}-actual.glb';export(a.source,target,attrs,I,D,extras)
  result[arm]=check(a.source,target,attrs,I,D,arm,c)
  print(arm,result[arm],flush=True)
 # Joint freeze contains actual native candidate GLB + source transfer maps, before motion/held evaluation.
 files=[*sorted(out.glob('*.glb')),ROOT/'protocol.json',ROOT/'prereg.sha256',ROOT/'source'/'source-receipt.json',ROOT/'reduced'/'receipt.json',*sorted((ROOT/'reduced').glob('*.npz')),*sorted(ROOT.glob('*.py'))]
 fr=dict(scope='joint actual native GLB freeze before any held poses',sourceSHA256=sha(a.source),cageSHA256=sha(a.cage),arms=result,files={str(p.relative_to(ROOT)):sha(p) for p in files})
 (out/'freeze.json').write_text(json.dumps(fr,indent=2));print('JOINT FREEZE',sha(out/'freeze.json'))
if __name__=='__main__':main()
