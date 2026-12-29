"""Local native exact matrix operations and frozen diagnostic pose roster, no source geometry reads."""
import numpy as np
from scipy.spatial.transform import Rotation
from functools import lru_cache
DEV={'rest':{},'left_forward25':{'UpperLeg_L':[('x',25)]},'adduct15':{'UpperLeg_L':[('z',15)],'UpperLeg_R':[('z',-15)]}}
HELD={'left_forward40':{'UpperLeg_L':[('x',40)]},'right_back30':{'UpperLeg_R':[('x',-30)]},'abduct20':{'UpperLeg_L':[('z',-20)],'UpperLeg_R':[('z',20)]},'mixed_walk':{'UpperLeg_L':[('x',28),('z',-8)],'UpperLeg_R':[('x',-18),('z',8)]}}
CLIPS=DEV|HELD
def local_trs(a):
 names=a['bones'];B=a['bind'];p=a['parent'];v=[]
 for i,b in enumerate(B):
  m=np.linalg.inv(B[p[i]])@b if p[i]>=0 else b.copy();s=np.linalg.norm(m[:3,:3],axis=0);q=Rotation.from_matrix(m[:3,:3]/s)
  v.append((m[:3,3],q,s))
 return v
def altered(q,ops,scale=1):
 for axis,deg in ops:q=q*Rotation.from_euler(axis,deg*scale,degrees=True)
 return q
def matrices(a,adj=None,scale=1.):
 names=a['bones'];B=a['bind'];p=a['parent'];L=[]
 for i,(t,q,s) in enumerate(local_trs(a)):
  q=altered(q,(adj or {}).get(names[i],[]),scale);m=np.eye(4);m[:3,:3]=q.as_matrix()*s;m[:3,3]=t;L.append(m)
 @lru_cache(None)
 def world(i):return world(int(p[i]))@L[i] if p[i]>=0 else L[i]
 return np.array([world(i)for i in range(len(B))])@np.linalg.inv(B)
def blended(a,n,M):
 J=a[n+'_J'];W=a[n+'_W'];return np.einsum('vj,vjab->vab',W,M[J])
def deform(a,n,M,P=None):
 v=a[n+'_P']if P is None else P;m=blended(a,n,M);return np.einsum('vab,vb->va',m[:,:3,:3],v)+m[:,:3,3]
