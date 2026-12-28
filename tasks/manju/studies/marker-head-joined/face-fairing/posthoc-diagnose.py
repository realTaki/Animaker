"""Read-only diagnostic of the frozen actual before/after; not a fitting stage."""
import argparse,json
from pathlib import Path
import numpy as np
from common import decode,weld,edges,normals,sha,dump
from fit import envelope
D=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--input',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 assert sha(a.input)==json.loads((D/'protocol.json').read_text())['input']['glb']
 assert sha(a.candidate)==json.loads((D/'candidate-freeze.json').read_text())['files']['candidate-fair.glb']
 _,_,P,F,_,_=decode(a.input);_,_,Q,G,_,_=decode(a.candidate);assert np.array_equal(F,G)
 w,iv,f=weld(P,F);w1=np.empty_like(w);w1[iv]=Q
 _,_,fn=normals(w,f);_,_,fn1=normals(w1,f);E,adj=edges(f);mid=w[E].mean(1)
 move=np.any(w1!=w,axis=1);en=envelope(w)>0;touch=move[f].any(1)
 old=np.degrees(np.arccos(np.clip(np.sum(fn[adj[:,0]]*fn[adj[:,1]],axis=1),-1,1)))
 new=np.degrees(np.arccos(np.clip(np.sum(fn1[adj[:,0]]*fn1[adj[:,1]],axis=1),-1,1)))
 x=np.abs(mid[:,0]);h=-mid[:,1];front=(fn[adj,2].min(1)>.25)&(mid[:,2]>.05)
 boundary=(en[E].sum(1)==1)|((envelope(mid)==0)&touch[adj].any(1))
 medial=front&(x>=.04)&(x<.12)&(h>=.61)&(h<.85)
 def describe(i):
  e=E[i];aa=adj[i];other=[int(next(v for v in f[t] if v not in e)) for t in aa]
  return {'weldedEdgeIDs':e.tolist(),'adjacentFaceIDs':aa.tolist(),'midpointXOverH':float(mid[i,0]),'midpointHeightDownOverH':float(-mid[i,1]),
   'turnOldDegrees':float(old[i]),'turnNewDegrees':float(new[i]),'turnIncreaseDegrees':float(new[i]-old[i]),
   'endpointDepthDeltaH':(w1[e,2]-w[e,2]).tolist(),'incidentThirdVertexDepthDeltaH':(w1[other,2]-w[other,2]).tolist(),
   'endpointEnvelope':envelope(w[e]).tolist(),'midpointEnvelope':float(envelope(mid[i:i+1])[0]),'incidentThirdVertexEnvelope':envelope(w[other]).tolist()}
 s=np.flatnonzero(boundary);ii=s[np.argsort((new-old)[s])[-4:][::-1]]
 t=np.flatnonzero(medial);jj=t[np.argsort(new[t])[-3:][::-1]]
 dump(a.output,{'scope':'Post-fit diagnostic of unchanged actual mesh readback; no new candidate, no changed gate. Normal turns are actual facet normals, not stored vertex N.',
 'sourceSHA256':sha(a.input),'candidateSHA256':sha(a.candidate),'worstBoundaryIncreases':[describe(i) for i in ii],
 'worstRemainingMedialTurns':[describe(i) for i in jj]})
if __name__=='__main__':main()
