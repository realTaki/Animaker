"""Actual hybrid native full GLB export, same preexisting original transfer routine and hard interface verification."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;sys.path.insert(0,str(R))
from glb_io import *
from transfer_export import transfer,check
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--cage',type=Path,required=True);a=p.parse_args()
 hp=json.load(open(H/'protocol.json'));assert sha(R/'candidate'/'freeze.json')==hp['originalABFreezeSHA256'] and sha(a.source)==EXPECTED and sha(a.cage)==PROTOCOL['cage_sha256']
 fr=json.load(open(R/'candidate'/'freeze.json'));assert all(sha(R/k)==v for k,v in fr['files'].items())
 G=np.load(H/'C-geometry-private.npz');r=np.load(H/'C-map-private.npz');c=json.load(open(a.cage));j,b=read(a.source);node,pr,A,F,T=head(j,b);attrs,D=transfer(A,T,F,r);I=r['I'];loops=json.load(open(H/'C-loops-private.json'))
 extras=dict(retopologyStudy=dict(arm='C',source='R194 same native source',method='protected original authored loops and shared seam, constrained exterior QEM'),units='metres',semanticLoops=loops,realMeshEdgeLoops=loops)
 target=H/'C-actual.glb';export(a.source,target,attrs,I,D,extras);result=check(a.source,target,attrs,I,D,'C',c)
 jb,bb=read(R/'candidate'/'B-actual.glb');nb,pb,B,IB,DB=head(jb,bb);gidx=G['lockedCandidateIDs'];src=G['lockedSourceIDs'];sourceIDs=G['oldSourceIDs'];pf=G['protectedFaceIndices']
 # Exact hard patch topology and actual native attribute/morph equality, not merely rest positions.
 exactA={k:bool(np.array_equal(v[gidx],B[k][src])) for k,v in attrs.items()}
 exactD={k:bool(np.array_equal(v[gidx],DB[k][src])) for k,v in D.items()}
 rows=np.asarray(c['faces']);L=np.unique([i for rings in c['loops'].values() for ring in rings for i in ring]);m=np.isin(rows,L).any(1)
 Bpatch=IB[np.repeat(m,2)];sameFaces=bool(np.array_equal(sourceIDs[I[pf]],Bpatch))
 assert all(exactA.values()) and all(exactD.values()) and sameFaces
 result.update(protectedNativeAttributeExact=exactA,protectedNativeMorphExact=exactD,protectedDirectedFaceExact=sameFaces,actualProtectedVertices=int(len(gidx)),actualProtectedTriangles=int(len(pf)),actualSeamEdges=int(len(G['seamCandidateIDs'])))
 files=[H/'protocol.json',H/'prereg-qem.sha256',H/'geometry-receipt.json',H/'mapping-receipt.json',H/'C-geometry-private.npz',H/'C-map-private.npz',H/'C-loops-private.json',H/'C-actual.glb',*sorted(H.glob('*.py')),H/'prereg.sha256']
 out=dict(scope='C joint candidate freeze before any native motion/geometry evaluation',ABFreezeSHA256=sha(R/'candidate'/'freeze.json'),sourceSHA256=sha(a.source),cageSHA256=sha(a.cage),arm=result,files={str(x.relative_to(H)):sha(x) for x in files})
 (H/'freeze.json').write_text(json.dumps(out,indent=2));print(result);print('C joint candidate freeze',sha(H/'freeze.json'))
if __name__=='__main__':main()
