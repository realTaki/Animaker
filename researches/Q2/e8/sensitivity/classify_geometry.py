"""Post-freeze supplementary geometry-only anatomical pair classification.
No source images, camera, held landmarks, fitting, or candidate changes."""
import ast,argparse,json,hashlib,time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from gnm.shape import gnm_numpy
P=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--strict-gate',type=Path,required=True);a=p.parse_args()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
fr=json.loads((P/'freeze.json').read_text());assert all(sha(P/f)==s for f,s in fr['files'].items());assert sha(a.strict_gate)==fr['original']['strictGate'];assert sha(a.original/'weights/gnm_head.npz')==fr['original']['model']
m=gnm_numpy.GNM.from_custom_file(a.original/'weights/gnm_head.npz');T=np.asarray(m.triangles,int);V=m()
for f in ast.parse(a.strict_gate.read_text()).body:
 if isinstance(f,ast.FunctionDef)and f.name in ('candidates','penetrating','exact'):exec(compile(ast.Module(body=[f],type_ignores=[]),str(a.strict_gate),'exec'),globals())
names=list(m.mesh_component_names);labels=np.full(len(T),-1,int)
for j,n in enumerate(names):
 ix=m.triangle_indices_for_group(n);assert (labels[ix]==-1).all();labels[ix]=j
assert (labels>=0).all()
ext=np.zeros(len(T),bool);ext[m.triangle_indices_for_group('skin_exterior')]=True;assert np.all(labels[ext]==names.index('skin'))
skin=labels==names.index('skin');expanded=np.array([('skin_exterior'if ext[i]else'skin_other')if skin[i]else names[labels[i]]for i in range(len(T))]);vis=np.zeros(len(T),bool);vis[m.triangle_indices_for_group('~eye_exteriors')]=True
def paired(v):
 t=time.perf_counter();q=exact(np.asarray(v,float),T,np.ones(len(T),bool));s=set(map(tuple,q.tolist()))
 c=Counter('|'.join(sorted([expanded[i],expanded[j]]))for i,j in s)
 exterior={x for x in s if ext[list(x)].all()}
 r={'allPairs':len(s),'rendererGroupPairs':int(sum(vis[list(x)].all()for x in s)),'sameNamedComponentPairs':int(sum(labels[i]==labels[j]for i,j in s)),'skinSkinPairs':int(sum(skin[list(x)].all()for x in s)),'skinExteriorSelfPairs':len(exterior),'skinExteriorWithOtherPairs':int(sum(ext[list(x)].any()and not ext[list(x)].all()for x in s)),'componentPairCounts':dict(sorted(c.items())),'seconds':time.perf_counter()-t}
 return r,s,exterior
mean,ms,me=paired(V);print('mean',mean,flush=True);R={}
for role in ('pilot','manju','willow'):
 R[role]={}
 for arm in ('B12','C96','D96'):
  q=np.load(P/'fit'/f'{role}-{arm}.npz');r,s,e=paired(q['vertices'])
  if arm=='B12':bs,be=s,e
  r.update({'newExteriorPairsVsMean':len(e-me),'removedExteriorPairsVsMean':len(me-e),'newExteriorPairsVsB12':len(e-be),'removedExteriorPairsVsB12':len(be-e),'newAllPairsVsB12':len(s-bs),'removedAllPairsVsB12':len(bs-s)})
  R[role][arm]=r;print(role,arm,'all',r['allPairs'],'exterior',r['skinExteriorSelfPairs'],'new ext vs B12',r['newExteriorPairsVsB12'],'skin-skin',r['skinSkinPairs'],flush=True)
out={'scope':'Supplementary post-freeze geometry-only classification of canonical raw global pair IDs by official GNM named triangle groups, not semantic approval of existing anatomical overlaps. Skin exterior means all vertices in actual skin_exterior group, not camera visibility. No new fitting or held/source image read.','freezeSha256':sha(P/'freeze.json'),'componentTriangleCounts':{n:int(np.sum(labels==j))for j,n in enumerate(names)},'exteriorSkinTriangleCount':int(ext.sum()),'mean':mean,'roles':R}
(P/'component-classification.json').write_text(json.dumps(out,indent=2)+'\n');print('classification',sha(P/'component-classification.json'),flush=True)
