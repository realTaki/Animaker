"""Post-freeze actual native morph samples and true strict crossing checks."""
import argparse,importlib.util,json,time
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from glb_io import *
H=Path(__file__).resolve().parent
W=[0.,.13,.29,.48,.67,.86,1.]
def topology(P,F):
 E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);un,inv,cnt=np.unique(np.sort(E,axis=1),axis=0,return_inverse=True,return_counts=True);sgn=(E[:,0]<E[:,1]).astype(int)*2-1;bad=np.bincount(inv,weights=sgn)
 adj=[set() for _ in P]
 for a,b in un:adj[a].add(int(b));adj[b].add(int(a))
 seen={0};stack=[0]
 for a in stack:
  for k in adj[a]-seen:seen.add(k);stack.append(k)
 t=P[F];d=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);k=np.sum(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])))/6
 return dict(E=len(un),Euler=int(len(P)-len(un)+len(F)),connected=len(seen)==len(P),nonTwoIncidence=int(np.sum(cnt!=2)),badOrientation=int(np.sum(bad!=0)),degenerateRest=int((d<=1e-12).sum()),minDoubleAreaMm2=float(d.min()*1e6),signedVolumeM3=float(k),finite=bool(np.isfinite(P).all()))
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--strict-gate',type=Path,required=True);a=p.parse_args();assert sha(a.source)==EXPECTED and sha(a.strict_gate)==PROTOCOL['strict_gate_sha256']
 fr=json.load(open(H/'freeze.json'));assert all(sha(H/k)==v for k,v in fr['files'].items())
 sp=importlib.util.spec_from_file_location('strict',a.strict_gate);strict=importlib.util.module_from_spec(sp);sp.loader.exec_module(strict)
 j,b=read(a.source);n,p,A,F,T=head(j,b);oral=np.unique(np.array(p['extras']['realMeshEdgeLoops']['Oral.seam']).ravel());srcmask=np.isin(F,oral).any(1);data={}
 for arm in 'C':
  j,b=read(H/f'{arm}-actual.glb');n,p,Aa,Fa,Ta=head(j,b);maps=np.load(H/'C-map-private.npz');data[arm]=(Aa,Fa,Ta,maps)
 result={'freezeSHA256':sha(H/'freeze.json'),'sourceSHA256':sha(a.source),'strictGateSHA256':sha(a.strict_gate),'arms':{}}
 for arm,(A0,F0,T0,mapping) in data.items():
  P=A0['POSITION'].astype(float);F0=F0.astype(int);D=T0['POSITION'].astype(float);moved=np.linalg.norm(D,axis=1)>1e-10
  if mapping is None:sel=np.isin(F0,oral).any(1)|moved[F0].any(1)
  else:
   sourceOralVertex=srcmask[mapping['sourceTriangle']];sel=(moved|sourceOralVertex)[F0].any(1)
  assert sel.any()
  t=P[F0];G=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);base=np.linalg.norm(G,axis=1);rows=[];tt=time.monotonic()
  for w in W:
   s=time.monotonic();V=P+w*D;t=V[F0];N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);d=np.linalg.norm(N,axis=1);dot=np.divide(np.einsum('ij,ij->i',G,N),base*d,out=np.zeros_like(d),where=(base*d)>0)
   local=strict.exact(V,F0,sel);whole=strict.exact(V,F0,np.ones(len(F0),bool)) if w in (0.,1.) else None
   row=dict(weight=w,localStrict=len(local),wholeStrict=len(whole) if whole is not None else None,allDegenerate=int((d<=1e-12).sum()),localDegenerate=int((d[sel]<=1e-12).sum()),localNormalDotMin=float(dot[sel].min()),localRotationsOver90=int((dot[sel]<0).sum()),localPairFirst=local[:6].tolist(),seconds=time.monotonic()-s)
   rows.append(row);print(arm,w,row['localStrict'],row['wholeStrict'],row['allDegenerate'],flush=True)
  result['arms'][arm]=dict(V=len(P),T=len(F0),topology=topology(P,F0),selectedLocalTriangles=int(sel.sum()),actualMovedVertices=int(moved.sum()),weights=rows,totalSeconds=time.monotonic()-tt)
 out=H/'evaluation';out.mkdir(exist_ok=True);(out/'physical-result.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
