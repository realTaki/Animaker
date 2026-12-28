"""Actual source Pilot R194 native left glove extraction with exact physical/render relation and bind-only measurements."""
import json,sys,hashlib,struct,collections,importlib.util
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def import_module(name,path):
 sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def boundary(F):
 ed=collections.defaultdict(list)
 for f in F:
  for a,b in zip(f,np.roll(f,-1)):ed[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
 assert all(len(v)<=2 for v in ed.values()) and all(v[0]==v[1][::-1] for v in ed.values() if len(v)==2)
 bd=[x[0] for x in ed.values() if len(x)==1];mapping=dict(bd);assert len(mapping)==len(bd)
 loops=[];seen=set()
 for a in sorted(mapping):
  if a in seen:continue
  loop=[a];seen.add(a)
  while mapping[loop[-1]]!=a:
   nxt=mapping[loop[-1]];assert nxt not in seen;seen.add(nxt);loop.append(nxt)
  loops.append(np.asarray(loop,int))
 return loops
def main():
 src=Path(sys.argv[1]);helper=Path(sys.argv[2]);plan=json.load(open(R/'prospective-plan.json'));assert sha(src)==plan['actualInputs']['sourceGLBSHA256']
 S=import_module('native_helper',helper);j,b=S.read(src);A,F,p=S.geom(j,b,190);V,ix,inv=np.unique(A['POSITION'],axis=0,return_index=True,return_inverse=True);G=inv[F]
 E=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);n,l=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(V),len(V))),directed=False)
 skin=j['skins'][0]['joints'];names={k:j['nodes'][i]['name'] for k,i in enumerate(skin)}
 dig=['pinky','ring','middle','index','thumb'];js=[[k for k,n in names.items() if n.startswith(d+'_') and n.endswith('_l')] for d in dig];handJ=[k for k,n in names.items() if n=='hand_l']+sum(js,[])
 left=(A['WEIGHTS_0']*np.isin(A['JOINTS_0'],handJ)).sum(1);k=int(np.argmax(np.bincount(l[inv],weights=left)))
 fi=np.flatnonzero(l[G[:,0]]==k);oldphys=np.unique(G[fi]);ridx=np.flatnonzero(l[inv]==k);rem=-np.ones(len(V),int);rem[oldphys]=np.arange(len(oldphys));FP=rem[G[fi]];P=V[oldphys];rawmap=rem[inv[ridx]];ridmap=-np.ones(len(A['POSITION']),int);ridmap[ridx]=np.arange(len(ridx));FR=ridmap[F[fi]]
 assert len(P)==4489 and len(FP)==8846 and len(ridx)==4648 and np.array_equal(P[rawmap],A['POSITION'][ridx])
 cuff,=boundary(FP);assert len(cuff)==130
 ib=S.acc(j,b,j['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);W=np.linalg.inv(ib);wi={n:k for k,n in enumerate(skin)};M=W[wi[87]];ori=M[:3,3];frame=np.c_[M[:3,1],-M[:3,0],M[:3,2]];assert np.max(abs(frame.T@frame-np.eye(3)))<2e-6
 local=(P-ori)@frame
 rods=[]
 for start in (96,100,92,88,104):rods.append((W[[wi[i] for i in range(start,start+4)],:3,3]-ori)@frame)
 rods=np.asarray(rods)
 # Semantic digit scores on actual raw vertices; physical proxy averages coincident render rows.
 scores=np.zeros((len(ridx),6))
 for f,z in enumerate(js):scores[:,f+1]=(A['WEIGHTS_0'][ridx]*np.isin(A['JOINTS_0'][ridx],z)).sum(1)
 scores[:,0]=1-scores[:,1:].sum(1);Sphys=np.zeros((len(P),6));counts=np.bincount(rawmap)
 for q in range(6):np.add.at(Sphys[:,q],rawmap,scores[:,q])
 Sphys/=counts[:,None];face_region=np.argmax(Sphys[FP].mean(1),axis=1)
 out=R/'source';out.mkdir(exist_ok=False)
 np.savez_compressed(out/'hand-private.npz',P=P,I=FP,local=local,cuff=cuff,rawIDs=ridx,faceIDs=fi,rawI=FR,rawToPhysical=rawmap,origin=ori,frame=frame,rods=rods,semantic=Sphys,faceRegion=face_region,**{x:A[x][ridx] for x in A if x!='POSITION'})
 eq={}
 for n in ('JOINTS_0','WEIGHTS_0'):
  # Compare native skin influence vectors independent of storage ordering.
  pass
 W0=np.zeros((len(ridx),158))
 for j0 in range(4):np.add.at(W0,(np.arange(len(ridx)),A['JOINTS_0'][ridx,j0]),A['WEIGHTS_0'][ridx,j0])
 varies=0.;rimerr=0.
 for u in np.unique(rawmap):
  a=W0[rawmap==u];e=float(np.abs(a-a[0]).max());varies=max(varies,e);rimerr=max(rimerr,e) if u in set(cuff) else rimerr
 rec=dict(sourceSHA256=sha(src),sourceHelperSHA256=sha(helper),sourceRawV=len(ridx),sourcePhysicalV=len(P),sourceT=len(FP),sourceCuff=len(cuff),sourceCuffSingleCycle=True,sourceExactWeldSkinMaxDiff=varies,sourceExactCuffSkinMaxDiff=rimerr,sourcePhysicalLabels={dig[i-1] if i else 'palmCuff':int((face_region==i).sum())for i in range(6)},sourceFrameAxesOrthogonality=float(np.max(abs(frame.T@frame-np.eye(3)))),sourcePrivateSHA256=sha(out/'hand-private.npz'))
 (out/'source-receipt.json').write_text(json.dumps(rec,indent=2));print(rec)
if __name__=='__main__':main()
