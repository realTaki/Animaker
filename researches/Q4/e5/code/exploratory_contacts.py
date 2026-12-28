"""Post-hoc actual rest head vs unchanged native optical/face-ink assemblies, not prereg gate."""
import argparse,importlib.util,json,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from glb_io import *
def local(n):
 if 'matrix' in n:return np.array(n['matrix']).reshape(4,4).T
 m=np.eye(4);m[:3,:3]=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()@np.diag(n.get('scale',[1,1,1]));m[:3,3]=n.get('translation',[0,0,0]);return m
def world(j):
 par={c:i for i,n in enumerate(j['nodes']) for c in n.get('children',[])};memo={}
 def f(i):
  if i not in memo:memo[i]=(f(par[i]) if i in par else np.eye(4))@local(j['nodes'][i])
  return memo[i]
 return [f(i) for i in range(len(j['nodes']))]
def transform(P,M):return P@M[:3,:3].T+M[:3,3]
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--strict-gate',required=True,type=Path);a=p.parse_args();assert sha(a.source)==EXPECTED and sha(a.strict_gate)==PROTOCOL['strict_gate_sha256']
 fr=json.load(open(ROOT/'candidate'/'freeze.json'));assert all(sha(ROOT/k)==v for k,v in fr['files'].items())
 j,b=read(a.source);M=world(j);node,pr,A,F,T=head(j,b)
 skin=j['skins'][node['skin']];joint=int(A['JOINTS_0'][0,0]);assert np.all(A['JOINTS_0'][:,0]==joint) and np.all(A['WEIGHTS_0'][:,0]==1)
 inv=acc(j,b,skin['inverseBindMatrices'])[joint].reshape(4,4).T;TM=M[skin['joints'][joint]]@inv
 # Actual source scene's opaque/moving optics, lash and brows are native independent parts.
 # Exclude all body/hair/clothes/weapon from this face-region probe.
 parts=[];P=[];Fop=[];role=[];offset=0
 names={'Torso','Legs','Coat','Hair','Temporal_roots','Pistol','Face'}
 for i,n in enumerate(j['nodes']):
  if 'mesh' not in n or n['name'] in names or 'skin' in n:continue
  m=j['meshes'][n['mesh']];pr0,=m['primitives'];V=acc(j,b,pr0['attributes']['POSITION']).astype(float);I=acc(j,b,pr0['indices']).reshape(-1,3).astype(int)
  # Native default actual weights/morphs at rest, no blink motion activated.
  for w,t in zip(n.get('weights',m.get('weights',[])),pr0.get('targets',[])):
   if w and 'POSITION' in t:V+=w*acc(j,b,t['POSITION']).astype(float)
  Q=transform(V,M[i]);P.append(Q);Fop.append(I+offset);offset+=len(V);r=n.get('extras',{}).get('role',n.get('extras',{}).get('name',n['name']))
  role.extend([r]*len(I));parts.append(dict(name=n['name'],role=r,triangles=len(I),maxRawToWorldDeltaMm=float(np.linalg.norm(Q-V,axis=1).max()*1000)))
 PP=np.concatenate(P);FF=np.concatenate(Fop);role=np.asarray(role);sp=importlib.util.spec_from_file_location('strict',a.strict_gate);strict=importlib.util.module_from_spec(sp);sp.loader.exec_module(strict)
 result={'scope':'Exploratory actual default bind/rest geometry head versus unchanged native optical/ink assemblies. Counts of true strict noncoplanar contacts, some intentional layering; different topology means count change cannot uniquely certify new/old physical contacts. No full character, no blink morph or swept collision, no fit. Native original joint/scene TRS and inverse bind applied.', 'freezeSHA256':sha(ROOT/'candidate'/'freeze.json'),'sourceSkinMatrixMaxIdentityDifference':float(np.max(np.abs(TM-np.eye(4)))),'parts':parts,'arms':{}}
 for arm,path in [('source',a.source),('A',ROOT/'candidate'/'A-actual.glb'),('B',ROOT/'candidate'/'B-actual.glb')]:
  jj,bb=read(path);n,p,Q,J,D=head(jj,bb);V=transform(Q['POSITION'].astype(float),TM);J=J.astype(int);X=np.concatenate([V,PP]);I=np.concatenate([J,FF+len(V)]);chosen=np.arange(len(I))>=len(J);st=time.monotonic();pairs=strict.exact(X,I,chosen);cross=pairs[(pairs[:,0]<len(J))&(pairs[:,1]>=len(J))]
  result['arms'][arm]={'actualGLBSHA256':sha(path),'crossTotal':len(cross),'byRole':{k:int(np.sum(role[cross[:,1]-len(J)]==k)) for k in np.unique(role)},'seconds':time.monotonic()-st};print(arm,result['arms'][arm],flush=True)
 (ROOT/'evaluation'/'exploratory-contacts.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
