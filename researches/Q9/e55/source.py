"""Exact original native source, conservative within-owner deformational identity."""
from pathlib import Path
from collections import defaultdict,Counter
import json,math,sys,hashlib,time
from itertools import combinations
from fractions import Fraction
import numpy as np
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from native_skin_palette import NativeGLB
SRC=R/'dist/pilot/anime-pilot.glb';SH='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dh=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def cfg():return json.load(open(D/'qualification-config.json'))
def source():
 assert S(SRC)==SH
 raw=NativeGLB(SRC.read_bytes());pose=PosedGLB(SRC);assert raw.doc==pose.doc
 d=raw.doc;c=cfg();rows=[x for x in pose.surfaces()if x[0]==c['selectedNativeNode']and x[2]==c['selectedNativeOwner']];assert len(rows)==1
 n,k,name,p=rows[0];node=d['nodes'][n];mesh=d['meshes'][node['mesh']];assert len(mesh['primitives'])==1 and not p.get('targets')and not mesh.get('weights')and not node.get('weights')
 at=p['attributes'];P=raw.array(at['POSITION']);F=raw.array(p['indices']).astype(int).reshape(-1,3);assert len(P)==36683 and len(F)==64336 and np.array_equal(F,pose.triangles(name,p))
 J=raw.array(at['JOINTS_0']);W=raw.array(at['WEIGHTS_0']);assert J.shape==W.shape==(len(P),4)and np.all(W>=0)and np.min(W.sum(1))>0
 skin=d['skins'][node['skin']];bones=skin['joints'];assert len(bones)==len(set(bones))==158 and np.all(J<len(bones))
 ib=raw.array(skin['inverseBindMatrices']).reshape(-1,4,4);assert np.isfinite(ib).all()
 return raw,pose,{'P':P,'F':F,'J':J,'W':W,'boneNodes':bones,'ib':ib,'node':n,'skin':node['skin'],'name':name,'clipNames':[x['name']for x in d['animations']]}
def effective_signature(j,w,bones):
 """Source stored Float32 values are exact binary rationals; aggregate positive global joint weight, normalize rationally. Same primitive has one fixed IBM row per global bone."""
 a=defaultdict(Fraction)
 for i,v in zip(j,w):
    if v>0:a[int(bones[int(i)])]+=Fraction(float(v))
 z=sum(a.values(),Fraction(0));assert z>0
 sig=tuple((i,(v/z).numerator,(v/z).denominator)for i,v in sorted(a.items()))
 return sig
def all_groups(z):
 p=z['P'];u,inv,cnt=np.unique(p,axis=0,return_inverse=True,return_counts=True);groups=defaultdict(list)
 for k,i in enumerate(inv):groups[int(i)].append(k)
 groups=[tuple(sorted(a))for a in groups.values() if len(a)>1];groups.sort(key=lambda x:x[0]);sg={i:effective_signature(z['J'][i],z['W'][i],z['boneNodes'])for g in groups for i in g}
 return groups,sg
def native(p,z,case):
 q=p.parts(only=(z['name'],),clip=case['clip'],time=case['time']);assert len(q)==1 and q[0].name==z['name']and q[0].points.shape==z['P'].shape and np.array_equal(q[0].triangles,z['F'])
 assert np.isfinite(q[0].points).all()
 return q[0].points
def pair_norm(sig):
 return {x:float(Fraction(n,d))for x,n,d in sig}
def gap(P,group):
 return max(float(np.linalg.norm(P[x]-P[y])*1000)for x,y in combinations(group,2))
