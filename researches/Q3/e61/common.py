"""Q3/e61 source-locked shared constants, no candidate or held data."""
from pathlib import Path
import hashlib,json,time,resource,sys,os
import numpy as np
D=Path(__file__).resolve().parent; ROOT=D.parents[1]; PRIOR=ROOT/'fit62/scouts/open-root-accent'; SOURCE=ROOT/'fit62/cloud-source'
N=384;SPAN=.20;PIX=SPAN/N*1000;ROW0=N/2+.06/(SPAN/N)
TRAIN=(0,45,90,135);STATION_FRACTIONS=np.arange(1,20)/20
HELD=(('root',22.5,18),('root',112.5,-17),('root',-70,24),('global',55,-15),('global',-25,18),('global',110,16))
SAMPLES=90;TOL=.35
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def wr(name,o):
 p=D/name
 with p.open('x',encoding='utf-8')as f:json.dump(o,f,indent=2,allow_nan=False);f.write('\n')
 return sha(p)
def rd(p):return json.loads(Path(p).read_text())
def verify_lock():
 x=rd(D/'prereg.json')
 for rel,digest in x['sourceAndCodeSHA256'].items():
  p=(ROOT/rel).resolve();assert p.is_relative_to(ROOT) and sha(p)==digest,rel
 return sha(D/'prereg.json')
def native():
 # Only acquisition and post-freeze evaluator call this function.
 sys.path.insert(0,str(PRIOR))
 import source as S
 sel,_=S.load();c=S.extract(sel,1975)
 old=rd(PRIOR/'source-qualification.json')['sourceCohort']['1975']
 assert old['eligible'] and len(c['P'])==71 and len(c['I'])==133
 for k,name in [('P','sourceP_SHA'),('I','sourceI_SHA'),('rootP','sourceRootP_SHA'),('hostP','retainedHostP_SHA'),('hostF','retainedHostI_SHA')]:
  assert ah(c[k])==old[name],k
 return S,c,old
def face_index(k):
 f=[]
 for i in range(k-2):
  for j in range(7):
   a=7*i+j;b=7*i+(j+1)%7;c=a+7;d=b+7
   f.extend(((a,b,c),(b,d,c)))
 for j in range(7):f.append((7*(k-2)+j,7*(k-2)+(j+1)%7,7*(k-1)))
 return np.array(f,dtype='<u2')
def mesh_from_world_rows(rows,ids):
 ids=np.array(ids,int);assert ids[0]==0 and ids[-1]==len(rows)-1 and np.all(np.diff(ids)>0)
 p=np.vstack((rows[ids[:-1]].reshape(-1,3),rows[ids[-1],0])).astype('<f4')
 return p,face_index(len(ids))
