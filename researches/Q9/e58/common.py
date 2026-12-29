"""Original native Akane fixed-identity posed QA domain, no strict labels here."""
import numpy as np,hashlib,json,time,os
from pathlib import Path
from posed_glb import PosedGLB
from strict_crossing_gate import candidates
D=Path(__file__).resolve().parent
SRC=Path(os.environ['ANIMAKE_AKANE_SOURCE'])
HAIR=Path(os.environ['ANIMAKE_AKANE_HAIR_EXTRACT'])
SOURCE='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409'
EXTRACT='17eadc2fe3c5f6081a1926bc72d1651ef554b8918721a45c52b53bbb0e05882f'
BUDGET=4096;OWNERS=(1,3)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def rot(axis,deg):
 a=np.radians(deg);c,s=np.cos(a),np.sin(a)
 if axis=='X':return np.array([[1,0,0],[0,c,-s],[0,s,c]])
 if axis=='Y':return np.array([[c,0,s],[0,1,0],[-s,0,c]])
 assert axis=='Z';return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def original():
 assert sha(SRC)==SOURCE and sha(HAIR)==EXTRACT
 m=PosedGLB(SRC);q=np.load(HAIR);assert len(m.doc.get('animations',[]))==0
 hs=[(n,k,name,p) for n,k,name,p in m.surfaces() if name=='Body/1'];assert len(hs)==1
 n,k,name,p=hs[0];assert p.get('material')==1 and len(p.get('targets',[]))==23
 F0=m.triangles(name,p);used,invf=np.unique(F0,return_inverse=True);f=invf.reshape(-1,3);assert np.array_equal(used,q['source_raw_index']) and np.array_equal(f,q['F']);P0=m.array(p['attributes']['POSITION'])[used];assert np.array_equal(P0,q['original_P']);vv,ii,iv=np.unique(P0,axis=0,return_index=True,return_inverse=True);hairf=iv[f];assert np.array_equal(vv[iv],P0)
 mparts=m.parts();hair=[r for r in mparts if r.name==name][0];rr=hair.points[used];assert np.max(abs(rr-q['P']))<=1e-9
 roots=sorted(m.doc['extensions']['VRM']['secondaryAnimation']['boneGroups'][0]['bones']);rootnames=[m.nodes[j]['name'] for j in roots];assert len(roots)==8 and set(rootnames)=={'hair_front.001','front_.L.001','front_.R.001','back.001','back_.L.001','back_.R.001','dog_ear.L.001','dog_ear.R.001'};names=[x for x in rootnames if not x.startswith('dog_ear')];s=[1 if i%2==0 else -1 for i in range(len(names))]
 turns={'rest':{},'H1':{n:rot('X',13*u)for n,u in zip(names,s)},'H2':{n:rot('Y',-16*u)for n,u in zip(names,s)},'H3':{n:rot('Z',21*u)for n,u in zip(names,s)}}
 parts=[(name,used,ii,iv,F0,hairf)]
 ff=[hairf];own=[q['physical_label']];off=len(ii)
 for r in mparts:
  if r.name==name:continue
  u,j=np.unique(r.triangles,return_inverse=True);g=j.reshape(-1,3);parts.append((r.name,u,None,None,r.triangles,g));ff.append(g+off);own.append(np.zeros(len(g),int));off+=len(u)
 F=np.vstack(ff);owner=np.concatenate(own);assert len(F)==48135 and [(int((owner==k).sum()))for k in OWNERS]==[1974,1330] and len(F0)==10945
 return m,parts,F,owner,names,turns

def pose(m,parts,turn):
 actual={x.name:x for x in m.parts(turn=turn)};pp=[];delta=0.
 for name,used,ii,iv,orig,g in parts:
  r=actual[name];assert np.array_equal(r.triangles,orig);p=r.points[used];assert np.isfinite(p).all()
  if ii is not None:
   δ=np.max(abs(p[ii][iv]-p));delta=max(delta,float(δ));p=p[ii]
  pp.append(p)
 return np.vstack(pp),delta

def timed(fn):
 w=time.perf_counter();c=time.process_time();z=fn();return z,{'wall_s':time.perf_counter()-w,'cpu_s':time.process_time()-c}
