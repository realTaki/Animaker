"""Exact actual authorized native original Siroino source. Sanitized basis builder never reads withheld target POSITION/NORMAL."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
digest=lambda p:hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
BASE=Path('${ANIMAKE_SIROINO_BUDGET_STUDY}')
PATHS={'native':BASE/'PC-original-copy.glb','lineage':BASE/'PC-original-copy-lineage.npz','originalSourceArrays':BASE/'PC-source-private.npz','originalSourceReceipt':BASE/'PC-source-receipt.json'}
EXPECTED={'native':'00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029','lineage':'ca6a91e4466257cf8a20e65a37f6bdd0a6618a3ff28e360c7365c3926cde15c1','originalSourceArrays':'0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3','originalSourceReceipt':'99cc4e1111918b4249ef69892eec88835f9c5720e44d719764045718d27167be'}
def cfg():return json.load(open(D/'config.json'))
def source():
 for k,p in PATHS.items():assert S(p)==EXPECTED[k]
 p=PosedGLB(PATHS['native']);part=p.parts();assert len(part)==1 and part[0].name==cfg()['sourceMesh'];mesh=p.doc['meshes'][0];pr=mesh['primitives'][0];names=mesh['extras']['targetNames'];assert len(names)==98 and len(pr['targets'])==98 and not np.any(mesh['weights'])
 # Source physical lineage exact. Native original source arrays file contains
 # author morph bank; read original F only, not any withheld target value.
 l=np.load(PATHS['lineage']);ids=np.asarray(l['render_source_vertex'],int);u,first,inv=np.unique(ids,return_index=True,return_inverse=True);F=inv[part[0].triangles];assert len(u)==8421 and np.array_equal(ids,inv)and np.array_equal(u,np.arange(len(u)))and np.array_equal(F,l['physical_source_F'])and np.array_equal(F,np.load(PATHS['originalSourceArrays'])['F'])and np.array_equal(l['physical_source_face'],np.arange(len(F)))and np.array_equal(part[0].points,part[0].points[first][inv])
 P=part[0].points[first];mask=P[:,1]<.15;left=mask&(P[:,0]>0);roi=np.all(left[F],axis=1);assert roi.sum()==2166 and len(np.flatnonzero(left))==1093
 return p,{'P':P,'F':F,'rawP':part[0].points,'first':first,'inv':inv,'sourceRawI':part[0].triangles,'mesh':mesh,'primitive':pr,'names':names,'footMask':mask,'leftMask':left,'roi':roi}
def name_pose(p,d,morphs=None,c=None):
 args={'morphs':morphs or {}}
 if c and c['clip']:args.update(clip=c['clip'],time=c['time'])
 if c and 'diagnosticToeWorldXDeg'in c:
    n=[i for i,x in enumerate(p.nodes)if x.get('name')=='Toe_L'];assert len(n)==1
    M=p.world()[n[0]][:3,:3];u,_,vh=np.linalg.svd(M);R0=u@vh;assert np.linalg.det(R0)>0
    ang=np.radians(c['diagnosticToeWorldXDeg']);s=np.sin(ang);co=np.cos(ang);Q=np.array([[1,0,0],[0,co,-s],[0,s,co]])
    args['turn']={'Toe_L':R0.T@Q@R0}
 r=p.parts(**args);assert len(r)==1 and np.array_equal(r[0].triangles,d['sourceRawI'])
 x=r[0].points;P=x[d['first']];dup=float(np.max(np.linalg.norm(x-P[d['inv']],axis=1)));assert dup<=1e-8 and np.isfinite(P).all()
 return P,dup
